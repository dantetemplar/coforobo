"""LeRobot v2.1: one 10 Hz row with causal sensor history and 100 Hz command chunks."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from coforobo import telemetry as signals
from coforobo.control.proprio import JOINTS
from coforobo.episode_video import CRF, GOP, VIDEO_PATH, Decoder, Encoder, video_info

FPS = 10
STRIDE = 100
CHUNK = 1000
DATA_PATH = 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
TASK = 'Pick up the portafilter, dispense coffee, tamp the grounds and return the tamper.'
LEFT = 'observation.images.left'
RIGHT = 'observation.images.right'
DEPTH = 'observation.images.depth_mm'
SIM_DEPTH = 'privileged.depth_mm'
CHANNELS = {'q':(45,), 'dq':(45,), 'tau':(45,), 'imu':(2,10), 'touch':(2,33)}


def data_path(root: Path, episode: int = 0) -> Path:
    return root / DATA_PATH.format(episode_chunk=episode//CHUNK,episode_index=episode)


def telemetry_path(root: Path, episode: int = 0) -> Path:
    return root / 'coforobo' / 'telemetry' / data_path(root,episode).name


def video_path(root: Path,key: str,episode: int=0) -> Path:
    return root / VIDEO_PATH.format(episode_chunk=episode//CHUNK,video_key=key,episode_index=episode)


def checksum(root: Path, episode: int = 0) -> str:
    digest = hashlib.sha256()
    features = json.loads((root/'meta/info.json').read_text())['features']
    tracks = [video_path(root,k,episode) for k,v in features.items() if v['dtype']=='video']
    aux = telemetry_path(root,episode)
    for path in (data_path(root,episode),*([aux] if aux.exists() else []),*tracks):
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1<<20),b''):
                digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    with path.open('x') as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write('\n')


def _images(item):
    encoded,depth,stereo,depth_key = item
    if isinstance(encoded,np.ndarray) and encoded.ndim==3:
        if encoded.dtype!=np.uint8 or encoded.shape[-1]!=3:
            raise ValueError('Expected raw uint8 RGB exposure')
        image = cv2.cvtColor(encoded,cv2.COLOR_RGB2BGR)
    else:
        image = cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Corrupt camera exposure')
    if stereo:
        left,right = np.hsplit(image,2)
        frames = {LEFT:left,RIGHT:right}
    else:
        frames = {LEFT:image}
    if depth is not None:
        if depth.shape!=frames[LEFT].shape[:2] or depth.dtype!=np.uint16:
            raise ValueError('Expected aligned uint16 millimetres')
        frames[depth_key] = pack_depth(depth)
    result = {}
    for key,bgr in frames.items():
        mean,std = cv2.meanStdDev(bgr)
        bounds = np.array([cv2.minMaxLoc(c)[:2] for c in cv2.split(bgr)])
        moments = np.column_stack((bounds,mean,std**2+mean**2))[::-1]
        result[key] = (bgr,bgr.shape,moments)
    return result


def _numeric(values):
    if values.ndim==1:
        return pa.array(values)
    if values.ndim==3:
        flat = pa.array(values.ravel())
        rows = pa.ListArray.from_arrays(np.arange(0,len(flat)+1,values.shape[2],dtype='i4'),flat)
        return pa.ListArray.from_arrays(np.arange(0,len(rows)+1,values.shape[1],dtype='i4'),rows)
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()),values.shape[1])


def _stats(x):
    x = x.astype(float)
    if x.ndim==1:
        x = x[:,None]
    return dict(min=x.min(0).tolist(),max=x.max(0).tolist(),mean=x.mean(0).tolist(),
                std=x.std(0).tolist(),count=[len(x)])


def _image_stats(rows):
    x = np.stack(rows)
    mean = x[:,:,2].mean(0)
    std = np.sqrt(np.maximum(0.,x[:,:,3].mean(0)-mean**2))
    return {**{k:(v[:,None,None]/255).tolist() for k,v in zip(('min','max','mean','std'),
            (x[:,:,0].min(0),x[:,:,1].max(0),mean,std),strict=True)},'count':[len(x)]}


def _schema(features):
    fields = []
    hf = {}
    for key,spec in features.items():
        dtype,shape = spec['dtype'],spec['shape']
        if dtype=='video':
            continue
        if len(shape)==2:
            # Hugging Face Array2D is stored as ordinary nested Parquet LISTs.
            field = pa.list_(pa.list_(pa.from_numpy_dtype(dtype)))
            spec = {'_type':'Array2D','shape':shape,'dtype':dtype}
            hf[key] = spec
            fields.append(pa.field(key,field,metadata={
                b'ARROW:extension:name':b'datasets.features.features.Array2DExtensionType',
                b'ARROW:extension:metadata':json.dumps([shape,dtype]).encode()}))
            continue
        if dtype=='image':
            field = pa.struct([('bytes',pa.binary()),('path',pa.string())])
            hf[key] = {'_type':'Image'}
        else:
            field = pa.from_numpy_dtype(dtype)
            item = {'_type':'Value','dtype':dtype}
            if shape!=[1]:
                field = pa.list_(field,shape[0])
                item = {'_type':'Sequence','feature':item,'length':shape[0]}
            hf[key] = item
        fields.append(pa.field(key,field))
    return pa.schema(fields,metadata={b'huggingface':json.dumps({'info':{'features':hf}}).encode()})


def _decode(payload):
    bgr = cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Corrupt LeRobot image')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)


DEPTH_ENCODING = 'av1-gray-log-mm-v1'
# Smooth grayscale survives 4:2:0. Reserve black for invalid rays and give
# manipulation distances most of the code space, with a coarse far range.
_CODES = [0,16,235,255]
_MM = [0,1,3500,65535]
_LOG = np.log1p(np.array(_MM)/300.)
_ENCODE = np.interp(np.log1p(np.arange(65536)/300.),_LOG,_CODES).round().astype('u1')
# Limited-range YUV420 -> RGB in PyAV and TorchCodec biases gray by one code.
_DECODE = (300*np.expm1(np.interp(np.arange(256)+1,_CODES,_LOG))).round().astype('u2')
_DECODE[:8] = 0
_DECODE[8:16] = 1


def pack_depth(mm):
    return cv2.cvtColor(_ENCODE[mm],cv2.COLOR_GRAY2BGR)


def unpack_depth(rgb,encoding=DEPTH_ENCODING):
    """Decode approximate millimetres, or exact bytes from legacy recordings."""
    if encoding==DEPTH_ENCODING:
        return _DECODE[rgb[...,1]]
    if encoding not in ('h264rgb-lossless-rg16le-bvalid','png-rg16le-bvalid'):
        raise ValueError(f'Unsupported depth encoding: {encoding}')
    mm = rgb[...,0].astype(np.uint16) | (rgb[...,1].astype(np.uint16)<<8)
    if not np.array_equal(rgb[...,2],(mm>0)*255):
        raise ValueError('Depth payload validity mismatch')
    return mm


def policy_features(features):
    """Apply before LeRobot maps *any* video (including privileged ones) to VISUAL."""
    allowed = {'observation.state','observation.state_hf',LEFT,RIGHT,DEPTH}
    return {k:v for k,v in features.items() if k in allowed}


def decision_data(sensors,desired,decisions,lag,episode,base,actuators,*,servo=False,labels=None):
    columns = signals.windows(sensors,desired,decisions,lag,servo=servo)
    if labels:
        if any(not k.startswith('privileged.') or len(v)!=len(decisions) for k,v in labels.items()):
            raise ValueError('Invalid privileged label keys or lengths')
        columns.update(labels)
    idx = np.arange(len(decisions),dtype=np.int64)
    columns.update(timestamp=(idx/FPS).astype('f'),frame_index=idx,episode_index=np.full_like(idx,episode),
                   index=idx+base,task_index=np.zeros_like(idx))
    features: dict[str,dict] = {k:dict(dtype=str(v.dtype),shape=list(v.shape[1:]) or [1],names=None)
                               for k,v in columns.items()}
    features['action']['names'] = [f'{10*i}ms.{name}' for i in range(10) for name in actuators]
    features['observation.state']['names'] = ([f'{k}.{name}' for k in ('q','dq','tau') for name in JOINTS]
        +[f'imu.{side}.{axis}' for side in ('pelvis','torso') for axis in
          ('qw','qx','qy','qz','wx','wy','wz','ax','ay','az')]
        +[f'touch.{side}.{j}' for side in ('left','right') for j in range(33)]
        +[f'previous.{name}' for name in actuators])
    return columns,features


def write_rows(path,columns,features):
    table = pa.Table.from_pydict({k:_numeric(v) for k,v in columns.items()},schema=_schema(features))
    pq.write_table(table,path,compression='zstd',compression_level=9,use_byte_stream_split=True,use_dictionary=False)


class Recording:
    """100 Hz windows in standard Parquet; previous 1 kHz exports are read-only inputs."""
    def __init__(self,root: Path,episode: int=0):
        root = Path(root)
        info = json.loads((root/'meta/info.json').read_text())
        if info['codebase_version']!='v2.1' or info['fps']!=FPS or not 0<=episode<info['total_episodes']:
            raise ValueError('Expected a Coforobo LeRobot v2.1 episode')
        with (root/'meta/coforobo.jsonl').open() as f:
            meta = next(json.loads(line) for i,line in enumerate(f) if i==episode)
        if meta['episode_index']!=episode:
            raise ValueError('Unexpected telemetry index')
        self.lag,self.rgb_lag = meta['lag_ms'],meta['rgb_lag_ms']
        self.samples = meta['samples']
        self.file = pq.ParquetFile(data_path(root,episode))
        self.decisions = np.arange(self.rgb_lag,self.samples,STRIDE)[:self.file.metadata.num_rows]
        if len(self.decisions)!=self.file.metadata.num_rows:
            raise ValueError('More frames than valid commands')
        if 'observation.state_hf' in info['features']:
            cols = ['observation.state','observation.state_hf','action']
            if 'target.servo' in info['features']:
                cols.append('target.servo')
            table = self.file.read(columns=cols)
            arrays = {key:np.asarray(table.column(key).to_pylist(),dtype='f') for key in cols}
        else:
            self.desired,self.channels = legacy_signals(root,episode)
            arrays = signals.windows(self.channels,self.desired,self.decisions,self.lag,servo=True)
        self.state = arrays['observation.state']
        self.history = arrays['observation.state_hf']
        self.actions = arrays['action'].reshape(-1,10,45)
        self.servo = arrays.get('target.servo')
        if self.history.shape!=(len(self.decisions),10,221) or self.state.shape!=(len(self.decisions),266):
            raise ValueError('Invalid H2 state windows')
        self.depth_key = SIM_DEPTH if SIM_DEPTH in info['features'] else DEPTH
        self.has_depth = self.depth_key in info['features']
        self.depth_source = meta.get('depth_source')
        self.depth_encoding = meta.get('depth_encoding')
        self.rgbd = self.has_depth and RIGHT not in info['features']
        self.tracks = {key:Decoder(video_path(root,key,episode),FPS,len(self.decisions))
                       for key,v in info['features'].items() if v['dtype']=='video'}
        self.ends = np.cumsum([self.file.metadata.row_group(i).num_rows for i in range(self.file.num_row_groups)])
        self._group = -1
        self._rows = None

    def targets(self,i,*,servo=False):
        if not 0<=i<len(self.decisions):
            raise IndexError(i)
        if servo:
            if self.servo is None:
                raise ValueError('No end-of-interval targets')
            values = self.servo[i:i+3].reshape(-1,45)
            times = self.decisions[i]+np.arange(19,300,20)
        else:
            values = self.actions[i:i+6].reshape(-1,45)[::2]
            times = self.decisions[i]+np.arange(30)*20
        ids = np.arange(len(times))
        valid = (times<self.samples)&(ids<len(values))
        return values[ids.clip(max=len(values)-1)],valid

    def _image(self,key,i):
        if not 0<=i<len(self.decisions):
            raise IndexError(i)
        if key in self.tracks:
            return self.tracks[key].read(int(i))
        group = int(np.searchsorted(self.ends,i,side='right'))
        if self._group!=group:
            self._rows = self.file.read_row_group(group,columns=[LEFT,DEPTH if self.rgbd else RIGHT])
            self._group = group
        index = i-int(self.ends[group-1] if group else 0)
        assert self._rows is not None
        return _decode(self._rows.column(key)[index].as_py()['bytes'])

    def stereo(self,i):
        return np.stack([self._image(LEFT,i),self._image(RIGHT,i)])

    def rgb(self,i):
        return self._image(LEFT,i)

    def depth_frame(self,i):
        if not self.has_depth:
            raise ValueError('This stereo recording has no depth track')
        return unpack_depth(self._image(self.depth_key,i),self.depth_encoding)

    def depth(self):
        return np.stack([self.depth_frame(i) for i in range(len(self.decisions))])


def legacy_signals(root,episode):
    table = pq.read_table(telemetry_path(root,episode))
    def matrix(k):
        return table.column(k).combine_chunks().values.to_numpy().reshape(len(table),-1)
    return matrix('desired'),np.column_stack([matrix(k) for k in CHANNELS])


class Writer:
    """Encode each completed episode as MP4, then publish info.json last."""
    def __init__(self,root: Path,task: str = TASK):
        self.root = Path(root)
        self.meta = self.root/'meta'
        self.meta.mkdir(parents=True,exist_ok=False)
        self.task = task
        self.episodes = self.frames = 0
        self.features = None
        self._append('tasks',dict(task_index=0,task=task))

    def _append(self, name, obj):
        with (self.meta/f'{name}.jsonl').open('a') as f:
            f.write(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')

    def add(self,values,desired,images,lag,rgb_lag,actuators,*,depth=None,source=None,
            stereo_depth=False,depth_source=None,labels=None,servo=False,render_pair=None):
        has_depth = depth is not None or render_pair is not None
        if render_pair is not None and (depth is not None or not stereo_depth or depth_source!='simulator'):
            raise ValueError('Lazy render requires simulator stereo + depth')
        if not has_depth and (stereo_depth or depth_source is not None):
            raise ValueError('Missing depth for requested camera schema')
        n = len(desired)
        ep = self.episodes
        if not (1<=lag<STRIDE and 1<=rgb_lag<STRIDE) or n<=rgb_lag:
            raise ValueError('Invalid lag or no complete decision')
        if len(actuators)!=45 or set(actuators)!=set(JOINTS):
            raise ValueError('Invalid actuator order')
        telemetry = {}
        for key,shape in {**CHANNELS,'desired':(45,)}.items():
            a = np.asarray(desired if key=='desired' else values[key],dtype=np.float32)
            if a.shape!=(n,*shape) or not np.isfinite(a).all():
                raise ValueError(f'Invalid robot channel {key}: {a.shape}')
            telemetry[key] = a.reshape(n,-1)
        ticks = np.arange(rgb_lag,n,STRIDE,dtype=np.int64)[:len(images)]
        length = len(ticks)
        if length==0 or len(images)>(n+STRIDE-1)//STRIDE or (depth is not None and len(depth)!=len(images)):
            raise ValueError('Invalid exposure count')
        # A partial export may have fewer images than the full recorded telemetry.
        sensors = np.column_stack([telemetry[k] for k in CHANNELS])
        columns,features = decision_data(sensors,telemetry['desired'],ticks,lag,ep,self.frames,actuators,
                                        servo=servo or (depth is not None and not stereo_depth),labels=labels)
        self._emit(columns,features,n,lag,rgb_lag,images,depth,stereo_depth,depth_source,source,render_pair)

    def add_prepared(self,columns,features,samples,lag,rgb_lag,source,render_pair):
        """Publish a complete, already-windowed stereo episode with bounded RGB-D rendering."""
        n = len(range(rgb_lag,samples,STRIDE))
        if (self.episodes or not 1<=lag<STRIDE or not 1<=rgb_lag<STRIDE or n==0
                or set(features)!=set(columns) or any(len(v)!=n or not np.isfinite(v).all() for v in columns.values())
                or columns['observation.state_hf'].shape!=(n,10,221) or columns['action'].shape!=(n,450)
                or not np.array_equal(columns['frame_index'],np.arange(n)) or columns['episode_index'].any()):
            raise ValueError('Invalid prepared episode')
        self._emit(columns,dict(features),samples,lag,rgb_lag,range(n),None,True,'simulator',source,render_pair)

    def _emit(self,columns,features,n,lag,rgb_lag,images,depth,stereo_depth,depth_source,source,render_pair):
        length = len(columns['frame_index'])
        ep = self.episodes
        depth_key = DEPTH
        has_depth = depth is not None or render_pair is not None
        depth_encoding = DEPTH_ENCODING if has_depth else None
        path = data_path(self.root,ep)
        path.parent.mkdir(exist_ok=True,parents=True)
        if path.exists():
            raise FileExistsError(path)
        stats = {k:_stats(v) for k,v in columns.items()}
        moments = {}
        tracks = {}
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
            for start in range(0,length,32):
                stop = min(length,start+32)
                if render_pair is not None:
                    # Generator runs on the calling thread: one owner of the GPU camera.
                    exposures = ((*render_pair(i),True,depth_key) for i in range(start,stop))
                else:
                    exposures = ((images[i],None if depth is None else depth[i],not has_depth or stereo_depth,depth_key)
                                 for i in range(start,stop))
                batch = list(pool.map(_images,exposures))
                for key,(_,shape,_) in batch[0].items():
                    features[key] = dict(dtype='video',shape=list(shape),names=['height','width','channels'],
                                         info=video_info(shape[1],shape[0],FPS,key==depth_key))
                if self.features is None:
                    self.features = features.copy()
                if features!=self.features:
                    raise ValueError('Mixed camera or actuator schemas')
                for key in batch[0]:
                    if key not in tracks:
                        tracks[key] = stack.enter_context(Encoder(video_path(self.root,key,ep),batch[0][key][1],
                                                                  FPS,depth=key==depth_key))
                    for row in batch:
                        tracks[key].append(row[key][0])
                        moments.setdefault(key,[]).append(row[key][2])
        write_rows(path,columns,features)
        stats.update({k:_image_stats(v) for k,v in moments.items()})
        self._append('episodes',dict(episode_index=ep,tasks=[self.task],length=length))
        self._append('episodes_stats',dict(episode_index=ep,stats=stats))
        self._append('coforobo',dict(episode_index=ep,lag_ms=int(lag),rgb_lag_ms=int(rgb_lag),
                    samples=n,source=source,telemetry_hz=100,action_hz=100,windows=10,rgb_crf=CRF,gop=GOP,
                    depth_source=depth_source,depth_unit='mm' if has_depth else None,
                    depth_dtype='uint16' if has_depth else None,
                    depth_axis='optical_z' if has_depth else None,
                    depth_encoding=depth_encoding))
        self.frames += length
        self.episodes += 1

    def finish(self):
        if not self.episodes:
            raise ValueError('No episodes')
        assert self.features is not None
        tracks = sum(v['dtype']=='video' for v in self.features.values())
        _json(self.meta/'info.json',dict(codebase_version='v2.1',robot_type='unitree_h2_dex3',
              total_episodes=self.episodes,total_frames=self.frames,total_tasks=1,total_videos=tracks*self.episodes,
              total_chunks=(self.episodes+CHUNK-1)//CHUNK,chunks_size=CHUNK,fps=FPS,
              splits={'train':f'0:{self.episodes}'},data_path=DATA_PATH,video_path=VIDEO_PATH,features=self.features))
        return self.root
