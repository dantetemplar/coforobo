"""CPU-side discovery and publication of independently rendered LeRobot episodes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

SOURCE_ROOT = '/data/bare_warp41_single_100'
OUT_ROOT = '/data/bare_warp41_stereo_depth_av1_v21'
LAS_ROOT = '/data/bare_student_warp41_rgbd_av1'


def discover(root: Path, name: str = '', limit: int = 0):
    if limit<0 or (name and (Path(name).name!=name or name=='..')):
        raise ValueError('Invalid episode selection')
    folders = root/'episodes'
    rows = []
    for folder in ([folders/name] if name else sorted(folders.iterdir())):
        path = folder/'result.json'
        if not path.is_file():
            continue
        payload = path.read_bytes()
        result = json.loads(payload)
        if not result.get('diagnosis',{}).get('physical') or result.get('failure'):
            continue
        files = ('render.npz','rows.parquet') if result.get('capture') else ('world.npz','packets.npz')
        for file in files:
            if not (folder/file).is_file():
                raise FileNotFoundError(folder/file)
        samples = int(result['samples'])
        lag = int(result['domain']['rgb_lag_ms'])
        if not 0<lag<100 or samples<=lag:
            raise ValueError(f'Invalid camera timing: {folder}')
        rows.append(dict(episode=folder.name,seed=result['seed'],samples=samples,rgb_lag_ms=lag,
                         frames=len(range(lag,samples,100)),physical=True,failure=None,
                         result_sha256=hashlib.sha256(payload).hexdigest()))
        if limit and len(rows)==limit:
            break
    if not rows:
        raise ValueError(f'No completed physical episodes in {folders} matching {name!r}')
    return rows


def validate(folder: Path, row, shared=False):
    from coforobo.episode_video import CRF, GOP, video_info
    from coforobo.lerobot21 import DEPTH, DEPTH_ENCODING, FPS, LEFT, RIGHT, data_path, video_path
    receipt = json.loads((folder/'info.json').read_text())
    info = json.loads((folder/'meta/info.json').read_text())
    expected = dict(format='lerobot-v2.1',renderer='warp',sensor='cuda',depth_encoding=DEPTH_ENCODING,
                    depth_source='las2-h' if shared else 'simulator',decisions=row['frames'],
                    rgb_encoding=f'av1-yuv420p-g{GOP}-crf{CRF}')
    for key in ('episode','seed','samples','frames','rgb_lag_ms'):
        expected[key] = row[key]
    if (any(receipt.get(k)!=v for k,v in expected.items()) or not receipt.get('data_sha256')
            or receipt['source']['result_sha256']!=row['result_sha256']):
        raise ValueError(f'Incompatible source or receipt: {folder}')
    keys = {LEFT,DEPTH} if shared else {LEFT,RIGHT,DEPTH}
    features = info['features']
    if (info['codebase_version']!='v2.1' or info['fps']!=FPS or info['total_episodes']!=1
            or info['total_frames']!=row['frames'] or not data_path(folder).is_file()
            or {k for k,v in features.items() if v['dtype']=='video'}!=keys):
        raise ValueError(f'Invalid LeRobot metadata: {folder}')
    for key in keys:
        if (features[key]['info']!=video_info(608,448,FPS,key==DEPTH)
                or not video_path(folder,key).is_file()):
            raise ValueError(f'Invalid video track {key}: {folder}')
    for key,shape in [('observation.state',[266]),('observation.state_hf',[10,221]),('action',[450]),
                      ('target.valid',[10]),('target.servo',[225]),('privileged.object_pose',[2,7])]:
        if features[key]['shape']!=shape:
            raise ValueError(f'Invalid {key}: {folder}')
    return receipt,info


def publish(root: Path, rows, shared=False, *, splits=None):
    """Publish an immutable, ordered snapshot. Only the two global indices change."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from coforobo.episode_video import check_track
    from coforobo.lerobot21 import FPS, Writer, _stats, checksum, data_path, video_path

    if not rows or len({r['episode'] for r in rows})!=len(rows):
        raise ValueError('Empty or repeated episode list')
    manifest = []
    for row in rows:
        receipt,_ = validate(root/'episodes'/row['episode'],row,shared)
        manifest.append(dict(row,data_sha256=receipt['data_sha256']))
    payload = ''.join(json.dumps(r,sort_keys=True)+'\n' for r in manifest)
    identity = payload
    if splits:
        start = 0
        for key,span in splits.items():
            a,b = map(int,span.split(':'))
            if a!=start or not a<b<=len(rows) or not key:
                raise ValueError('Non-contiguous episode split')
            start = b
        if start!=len(rows):
            raise ValueError('Missing episodes from split')
        identity += json.dumps(splits,sort_keys=True)
    dest = root/'datasets'/hashlib.sha256(identity.encode()).hexdigest()[:20]
    report = dict(path=str(dest),episodes=len(rows),frames=sum(r['frames'] for r in rows))
    if dest.exists():
        if (dest/'meta/manifest.jsonl').read_text()!=payload or not (dest/'meta/info.json').is_file():
            raise ValueError(f'Incomplete snapshot: {dest}')
        return report
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'dataset'
        writer = Writer(stage)
        for i,row in enumerate(manifest):
            folder = root/'episodes'/row['episode']
            receipt,info = validate(folder,row,shared)
            if checksum(folder)!=row['data_sha256']:
                raise ValueError(f'Corrupt episode: {folder}')
            features = info['features']
            if writer.features is not None and writer.features!=features:
                raise ValueError('Mixed camera or actuator schemas')
            writer.features = features
            def single(name):
                return json.loads((folder/'meta'/f'{name}.jsonl').read_text())
            episode,stats,meta = map(single,('episodes','episodes_stats','coforobo'))
            n = row['frames']
            table = pq.read_table(data_path(folder))
            if (len(table)!=n or episode['length']!=n or episode['tasks']!=[writer.task]
                    or meta['source']['episode']!=row['episode'] or meta['depth_encoding']!=receipt['depth_encoding']
                    or meta['source']['result_sha256']!=row['result_sha256']
                    or meta['depth_source']!=receipt['depth_source'] or meta['rgb_lag_ms']!=row['rgb_lag_ms']
                    or not np.array_equal(table['frame_index'].to_numpy(),np.arange(n))):
                raise ValueError(f'Misaligned episode: {folder}')
            for k,values in [('episode_index',np.full(n,i,dtype='int64')),('index',np.arange(n)+writer.frames)]:
                table = table.set_column(table.schema.get_field_index(k),table.schema.field(k),pa.array(values))
                stats['stats'][k] = _stats(values)
            path = data_path(stage,i)
            path.parent.mkdir(parents=True,exist_ok=True)
            pq.write_table(table,path,compression='zstd',compression_level=9,use_byte_stream_split=True,use_dictionary=False)
            for key,feature in features.items():
                if feature['dtype']=='video':
                    target = video_path(stage,key,i)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    copyfile(video_path(folder,key),target)
                    check_track(target,n,FPS)
            for name,obj in [('episodes',episode),('episodes_stats',stats),('coforobo',meta)]:
                writer._append(name,dict(obj,episode_index=i))
            writer.frames += n
            writer.episodes += 1
        (stage/'meta/manifest.jsonl').write_text(payload)
        writer.finish()
        if splits:
            index = stage/'meta/info.json'
            header = json.loads(index.read_text())
            header['splits'] = splits
            index.write_text(json.dumps(header,indent=2,allow_nan=False)+'\n')
        stage.rename(dest)
    return report
