"""LeRobot v2.1 decision rows and a lossless, robot-only 1 kHz Parquet sidecar."""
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
    for path in (data_path(root,episode),telemetry_path(root,episode),*tracks):
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1<<20),b''):
                digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    with path.open('x') as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write('\n')


def _images(item):
    encoded,depth = item
    image = cv2.imdecode(np.frombuffer(encoded,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Corrupt camera exposure')
    if depth is None:
        left,right = np.hsplit(image,2)
        frames = {LEFT:left,RIGHT:right}
    else:
        if depth.shape!=image.shape[:2] or depth.dtype!=np.uint16:
            raise ValueError('Expected aligned uint16 millimetres')
        # Lossless RGB bytes = [low, high, valid]. No lossy video or 8-bit depth quantization.
        packed = np.stack([(depth>0)*255,depth>>8,depth&255],axis=-1).astype('u1')
        frames = {LEFT:image,DEPTH:packed}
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
    return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()),values.shape[1])


def _stats(x):
    x = x.reshape(len(x),-1).astype(float)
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


def unpack_depth(rgb):
    """Recover uint16 mm from a lossless RGB frame. Zero denotes invalid disparity."""
    mm = rgb[...,0].astype(np.uint16) | (rgb[...,1].astype(np.uint16)<<8)
    if not np.array_equal(rgb[...,2],(mm>0)*255):
        raise ValueError('Depth payload validity mismatch')
    return mm


class Recording:
    """MP4 or legacy embedded frames plus 1 kHz channels for the H2 policy."""
    def __init__(self,root: Path,episode: int=0):
        root = Path(root)
        info = json.loads((root/'meta/info.json').read_text())
        if info['codebase_version']!='v2.1' or info['fps']!=FPS or not 0<=episode<info['total_episodes']:
            raise ValueError('Expected a Coforobo LeRobot v2.1 episode')
        with (root/'meta/coforobo.jsonl').open() as f:
            meta = next(json.loads(line) for i,line in enumerate(f) if i==episode)
        if meta['episode_index']!=episode or meta['telemetry_hz']!=1000:
            raise ValueError('Unexpected telemetry index')
        self.lag,self.rgb_lag = meta['lag_ms'],meta['rgb_lag_ms']
        self.file = pq.ParquetFile(data_path(root,episode))
        table = pq.read_table(telemetry_path(root,episode))
        def matrix(key):
            column = table.column(key).combine_chunks()
            return column.values.to_numpy().reshape(len(column),-1)
        self.desired = matrix('desired')
        self.channels = np.column_stack([matrix(k) for k in CHANNELS])
        if len(self.desired)!=meta['samples'] or self.channels.shape!=(len(self.desired),221):
            raise ValueError('Telemetry schema mismatch')
        self.decisions = np.arange(self.rgb_lag,len(self.desired),STRIDE)[:self.file.metadata.num_rows]
        if len(self.decisions)!=self.file.metadata.num_rows:
            raise ValueError('More frames than valid commands')
        self.rgbd = DEPTH in info['features']
        self.tracks = {key:Decoder(video_path(root,key,episode),FPS,len(self.decisions))
                       for key,v in info['features'].items() if v['dtype']=='video'}
        self.ends = np.cumsum([self.file.metadata.row_group(i).num_rows for i in range(self.file.num_row_groups)])
        self._group = -1
        self._rows = None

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

    def depth(self):
        return np.stack([unpack_depth(self._image(DEPTH,i)) for i in range(len(self.decisions))])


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

    def add(self,values,desired,images,lag,rgb_lag,actuators,*,depth=None,source=None):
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
        prev = telemetry['desired'][ticks-1]
        measured = np.maximum(0,ticks-lag)
        state = np.column_stack([*(telemetry[k][measured] for k in CHANNELS),prev])
        idx = np.arange(length,dtype=np.int64)
        columns = {'observation.state':state,'action':telemetry['desired'][ticks],
                   'timestamp':(idx/FPS).astype('f'),'frame_index':idx,'episode_index':np.full_like(idx,ep),
                   'index':idx+self.frames,'task_index':np.zeros_like(idx)}
        features: dict[str,dict] = {k:dict(dtype=str(v.dtype),shape=[int(v.size//length)],names=None)
                    for k,v in columns.items()}
        features['action']['names'] = list(actuators)
        features['observation.state']['names'] = ([f'{k}.{name}' for k in ('q','dq','tau') for name in JOINTS]
            +[f'imu.{side}.{axis}' for side in ('pelvis','torso') for axis in
              ('qw','qx','qy','qz','wx','wy','wz','ax','ay','az')]
            +[f'touch.{side}.{j}' for side in ('left','right') for j in range(33)]
            +[f'previous.{name}' for name in actuators])
        path = data_path(self.root,ep)
        aux = telemetry_path(self.root,ep)
        for dest in (path,aux):
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():
                raise FileExistsError(dest)
        stats = {k:_stats(v) for k,v in columns.items()}
        moments = {}
        tracks = {}
        with ExitStack() as stack:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=3))
            for start in range(0,length,32):
                stop = min(length,start+32)
                batch = list(pool.map(_images,((images[i],None if depth is None else depth[i])
                                               for i in range(start,stop))))
                for key,(_,shape,_) in batch[0].items():
                    features[key] = dict(dtype='video',shape=list(shape),names=['height','width','channels'],
                                         info=video_info(shape[1],shape[0],FPS,key==DEPTH))
                if self.features is None:
                    self.features = features.copy()
                if features!=self.features:
                    raise ValueError('Mixed camera or actuator schemas')
                for key in batch[0]:
                    if key not in tracks:
                        tracks[key] = stack.enter_context(Encoder(video_path(self.root,key,ep),batch[0][key][1],
                                                                  FPS,depth=key==DEPTH))
                    for row in batch:
                        tracks[key].append(row[key][0])
                        moments.setdefault(key,[]).append(row[key][2])
        table = pa.Table.from_pydict({k:_numeric(v) for k,v in columns.items()},schema=_schema(features))
        pq.write_table(table,path,compression='zstd',use_dictionary=False)
        stats.update({k:_image_stats(v) for k,v in moments.items()})
        pq.write_table(pa.table({k:_numeric(v) for k,v in telemetry.items()}),aux,
                       compression='zstd',use_dictionary=False,use_byte_stream_split=True)
        self._append('episodes',dict(episode_index=ep,tasks=[self.task],length=length))
        self._append('episodes_stats',dict(episode_index=ep,stats=stats))
        self._append('coforobo',dict(episode_index=ep,lag_ms=int(lag),rgb_lag_ms=int(rgb_lag),
                    samples=n,source=source,telemetry_hz=1000,rgb_crf=CRF,gop=GOP,
                    depth_encoding='h264rgb-lossless-rg16le-bvalid' if depth is not None else None))
        self.frames += length
        self.episodes += 1

    def finish(self):
        if not self.episodes:
            raise ValueError('No episodes')
        _json(self.meta/'info.json',dict(codebase_version='v2.1',robot_type='unitree_h2_dex3',
              total_episodes=self.episodes,total_frames=self.frames,total_tasks=1,total_videos=2*self.episodes,
              total_chunks=(self.episodes+CHUNK-1)//CHUNK,chunks_size=CHUNK,fps=FPS,
              splits={'train':f'0:{self.episodes}'},data_path=DATA_PATH,video_path=VIDEO_PATH,features=self.features))
        return self.root
