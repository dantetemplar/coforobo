"""Validate complete teacher captures, export stereo + Z, then seal a seed-disjoint release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.probes.coffee300 import TARGET, validate_result
from experiments.probes.student_dataset import discover, publish, validate


def select(root: Path,*,total=TARGET):
    """One physical trajectory per seed. Never fill gaps by repeating variants."""
    rows = discover(root)
    selected = []
    seen: set[int] = set()
    commands: set[str] = set()
    poses: set[str] = set()
    for row in rows:
        name = row['episode']
        data = json.loads((root/'episodes'/name/'result.json').read_text())
        validate_result(data)
        capture = data['capture']
        seed = row['seed']
        if seed in seen:
            continue
        for key,hashes in [('commands_sha256',commands),('poses_sha256',poses)]:
            value = capture[key]
            if value in hashes or len(value)!=64:
                raise ValueError(f'Non-unique trajectory: {name} {key}')
            hashes.add(value)
            row[key] = value
        seen.add(seed)
        row.update(metrics=data['metrics'],coffee_kg=data['diagnosis']['coffee_kg'],
                   physics=data['physics'],tags=data['tags'],params=data['params'])
        selected.append(row)
        if len(selected)==total:
            break
    return selected


def partition(rows,total=TARGET):
    if len(rows)!=total or len({r['seed'] for r in rows})!=total or total<10:
        raise ValueError('Refusing to release a partial or non-independent dataset')
    ordered = sorted(rows,key=lambda r:hashlib.sha256(f"coffee300/v1/{r['seed']}".encode()).digest())
    held = total//10
    train = total-2*held
    return ordered,{'train':f'0:{train}','val':f'{train}:{train+held}','test':f'{train+held}:{total}'}


def verify(source,shard,row):
    import av
    import numpy as np
    import pyarrow.parquet as pq

    from coforobo.episode_video import check_track
    from coforobo.lerobot21 import DEPTH, FPS, LEFT, RIGHT, checksum, data_path, unpack_depth, video_path
    from coforobo.util import digest

    receipt,_ = validate(shard,row)
    if receipt['data_sha256']!=checksum(shard):
        raise ValueError('Shard checksum mismatch')
    result = json.loads((source/'result.json').read_text())
    validate_result(result)
    capture = result['capture']
    if (receipt['source_physics']!=result['physics'] or digest(source/'result.json')!=row['result_sha256']
            or digest(source/'render.npz')!=capture['render_sha256']
            or digest(source/'rows.parquet')!=capture['rows_sha256']):
        raise ValueError('Input hash mismatch')
    data = pq.read_table(data_path(shard))
    if len(data)!=row['frames'] or not data.equals(pq.read_table(source/'rows.parquet')):
        raise ValueError('Changed decision rows')
    n = len(data)
    decision = np.arange(row['rgb_lag_ms'],row['samples'],100)
    np.testing.assert_array_equal(data['frame_index'].to_numpy(),np.arange(n))
    np.testing.assert_array_equal(data['timestamp'].to_numpy(),(np.arange(n)/FPS).astype('f'))
    np.testing.assert_array_equal(data['target.valid'].to_pylist(),decision[:,None]+np.arange(10)*10<row['samples'])
    np.testing.assert_array_equal(data['privileged.seed'].to_numpy(),np.full(n,row['seed']))
    digests = {}
    for key in (LEFT,RIGHT,DEPTH):
        path = video_path(shard,key)
        check_track(path,n,FPS)
        digests[key] = digest(path)
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            stream.codec_context.thread_count = 2
            count = 0
            for i,frame in enumerate(video.decode(stream)):
                if (frame.pts is None or frame.pts*stream.time_base*FPS!=i or
                        frame.width!=608 or frame.height!=448):
                    raise ValueError(f'Misaligned decoded frame {key}/{i}')
                if i%50==0 or i==n-1:
                    rgb = frame.to_ndarray(format='rgb24')
                    if key==DEPTH:
                        if np.mean(unpack_depth(rgb)>0)<.1:
                            raise ValueError(f'Missing geometry in {key}/{i}')
                    elif rgb.std()<2.:
                        raise ValueError(f'Blank video {key}/{i}')
                count += 1
            if count!=n:
                raise ValueError(f'Incomplete decode of {path}')
    if len(set(digests.values()))!=3:
        raise ValueError('Duplicate camera tracks')
    return dict(data_sha256=receipt['data_sha256'],result_sha256=row['result_sha256'],tracks=digests,
                frames=n,episode=row['episode'],seed=row['seed'])


def render(root: Path,dest: Path,row):
    from experiments.probes.bare_student import export_episode
    source = root/'episodes'/row['episode']
    target = dest/'episodes'/row['episode']
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        receipt,_ = validate(target,row)
        checked = json.loads((target/'verified.json').read_text())
        if checked['data_sha256']!=receipt['data_sha256'] or checked['result_sha256']!=row['result_sha256']:
            raise ValueError('Stale export')
        return checked
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)/row['episode']
        export_episode(source,stage,progress=False)
        checks = verify(source,stage,row)
        (stage/'verified.json').write_text(json.dumps(checks,indent=2))
        stage.rename(target)
    return checks


def release(dest,rows):
    ordered,splits = partition(rows)
    video_hashes = set()
    for row in ordered:
        stamp = json.loads((dest/'episodes'/row['episode']/'verified.json').read_text())
        if (stamp['result_sha256']!=row['result_sha256'] or stamp['frames']!=row['frames']
                or stamp['episode']!=row['episode'] or stamp['seed']!=row['seed']):
            raise ValueError('Unverified episode')
        info,_ = validate(dest/'episodes'/row['episode'],row)
        if stamp['data_sha256']!=info['data_sha256']:
            raise ValueError('Verified episode changed since decoding')
        for digest in stamp['tracks'].values():
            if digest in video_hashes:
                raise ValueError('Identical videos across episodes')
            video_hashes.add(digest)
        row['video_sha256'] = stamp['tracks']
    if len(video_hashes)!=TARGET*3:
        raise ValueError('Missing video hashes')
    return publish(dest,ordered,splits=splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--action',choices=['list','render','release'],default='list')
    parser.add_argument('--limit',type=int,default=0)
    args = parser.parse_args()
    rows = select(args.source)
    print('Accepted unique seeds',len(rows),'frames',sum(r['frames'] for r in rows),flush=True)
    if args.action=='render':
        import cv2
        import torch
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        todo = [r for r in rows if not (args.destination/'episodes'/r['episode']/'verified.json').exists()]
        from time import monotonic
        for row in todo[:args.limit or None]:
            start = monotonic()
            result = render(args.source,args.destination,row)
            print('Verified',result['episode'],result['frames'],round(monotonic()-start,1),flush=True)
    if args.action=='release':
        print(json.dumps(release(args.destination,rows)))


if __name__=='__main__':
    main()
