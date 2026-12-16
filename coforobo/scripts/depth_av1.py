"""Migrate lossless LeRobot depth to AV1 observations; preserve RGB and rows."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

import av
import cv2
import numpy as np

from coforobo.episode_video import Encoder, video_info
from coforobo.lerobot21 import (
    DEPTH,
    DEPTH_ENCODING,
    FPS,
    SIM_DEPTH,
    _image_stats,
    data_path,
    pack_depth,
    unpack_depth,
    video_path,
)


def _convert(job):
    src,dest,key,i,n,encoding = job
    path = video_path(dest,DEPTH,i)
    cv2.setNumThreads(1)
    with av.open(str(video_path(src,key,i))) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        with Encoder(path,(stream.codec_context.height,stream.codec_context.width,3),FPS,depth=True) as track:
            for frame in video.decode(stream):
                mm = unpack_depth(frame.to_ndarray(format='rgb24'),encoding)
                track.append(pack_depth(mm))
        if track.count!=n:
            raise ValueError('Depth length mismatch')
    moments = []
    with av.open(str(path)) as video:
        video.streams.video[0].codec_context.thread_count = 2
        for frame in video.decode(video=0):
            rgb = frame.to_ndarray(format='rgb24')
            mean,std = cv2.meanStdDev(rgb)
            bounds = np.array([cv2.minMaxLoc(c)[:2] for c in cv2.split(rgb)])
            moments.append(np.column_stack((bounds,mean,std**2+mean**2)))
    if len(moments)!=n:
        raise ValueError('Incomplete depth decode')
    print(i,n,path.stat().st_size,flush=True)
    return _image_stats(moments)


def convert(src: Path,dest: Path,workers: int):
    meta = src/'meta'
    info = json.loads((meta/'info.json').read_text())
    features = info['features']
    key = SIM_DEPTH if SIM_DEPTH in features else DEPTH
    spec = features.pop(key)
    if 'observation.state_hf' not in features:
        raise ValueError('Run coforobo.scripts.repack first to build windowed rows')
    if info['fps']!=FPS or spec['dtype']!='video' or DEPTH in features:
        raise ValueError('Expected a single 10 Hz depth video per episode')
    def rows(name):
        return [json.loads(line) for line in (meta/name).read_text().splitlines()]
    records,stats,episodes = map(rows,('coforobo.jsonl','episodes_stats.jsonl','episodes.jsonl'))
    jobs = []
    dest.mkdir(parents=True,exist_ok=False)
    for i,(rec,ep) in enumerate(zip(records,episodes,strict=True)):
        if rec['depth_encoding']!='h264rgb-lossless-rg16le-bvalid' or rec['episode_index']!=i or ep['episode_index']!=i:
            raise ValueError('Expected ordered lossless episodes')
        jobs.append((src,dest,key,i,ep['length'],rec['depth_encoding']))
        paths = [data_path(src,i),*(video_path(src,k,i) for k,v in features.items() if v['dtype']=='video')]
        for path in paths:
            target = dest/path.relative_to(src)
            target.parent.mkdir(parents=True,exist_ok=True)
            copyfile(path,target)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for rec,row,moments in zip(records,stats,pool.map(_convert,jobs),strict=True):
            rec.pop('depth_bgr_sha256',None)
            rec['depth_encoding'] = DEPTH_ENCODING
            row['stats'].pop(key)
            row['stats'][DEPTH] = moments
    h,w,_ = spec['shape']
    spec['info'] = video_info(w,h,FPS,True)
    features[DEPTH] = spec
    out = dest/'meta'
    out.mkdir()
    for name in ('episodes.jsonl','tasks.jsonl'):
        copyfile(meta/name,out/name)
    for name,data in [('coforobo.jsonl',records),('episodes_stats.jsonl',stats)]:
        (out/name).write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in data))
    (out/'info.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    convert(args.source,args.dest,args.workers)
