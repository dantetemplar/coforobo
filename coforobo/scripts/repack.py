"""Migrate old LeRobot video sets to native windowed Parquet without transcoding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pyarrow.parquet as pq

from coforobo.lerobot21 import (
    DEPTH,
    RIGHT,
    SIM_DEPTH,
    STRIDE,
    _stats,
    data_path,
    decision_data,
    legacy_signals,
    video_path,
    write_rows,
)
from coforobo.telemetry import privileged


def _rows(path,rows):
    with path.open('x') as out:
        for row in rows:
            out.write(json.dumps(row,allow_nan=False)+'\n')


def repack(source: Path,dest: Path,*,extra=None,archive=None):
    from coforobo.scripts.sim_depth import resolve
    src = source/'meta'
    old = json.loads((src/'info.json').read_text())
    if old['codebase_version']!='v2.1' or old['fps']!=10 or not old['video_path']:
        raise ValueError('Expected LeRobot v2.1 video source at 10 fps')
    windowed = 'observation.state_hf' in old['features']
    if extra is None:
        dest.mkdir(parents=True,exist_ok=False)
        records = [json.loads(row) for row in (src/'coforobo.jsonl').read_text().splitlines()]
        stats = [json.loads(row) for row in (src/'episodes_stats.jsonl').read_text().splitlines()]
        info = old
    else:
        info,records,stats = extra
    meta = dest/'meta'
    meta.mkdir(exist_ok=False)
    episodes = [json.loads(row) for row in (src/'episodes.jsonl').read_text().splitlines()]
    if len(records)!=info['total_episodes']:
        raise ValueError('Incomplete episode metadata')
    worlds = list(resolve(archive,records)) if archive is not None else None
    features = None
    base = 0
    for i,(rec,episode,stat) in enumerate(zip(records,episodes,stats,strict=True)):
        if any(row['episode_index']!=i for row in (rec,episode,stat)):
            raise ValueError('Episode index mismatch')
        n = episode['length']
        ticks = np.arange(rec['rgb_lag_ms'],rec['samples'],STRIDE)[:n]
        if len(ticks)!=n:
            raise ValueError('Mismatched sensor alignment')
        labels = None
        if worlds is not None:
            from coforobo.scripts.sim_depth import _model
            folder,inputs = worlds[i]
            domain = _model(folder,inputs)
            if domain.seed!=rec['source']['seed']:
                raise ValueError('Seed mismatch')
            with np.load(folder/'world.npz',allow_pickle=False) as world:
                labels = privileged(world,vars(domain),n)
        if windowed:
            schema = {k:v for k,v in old['features'].items() if v['dtype']!='video'}
            table = pq.read_table(data_path(source,i))
            columns = {k:np.asarray(table.column(k).to_pylist(),dtype=v['dtype']) for k,v in schema.items()}
            if labels:
                for key,values in labels.items():
                    columns[key] = values
                    schema[key] = dict(dtype=str(values.dtype),shape=list(values.shape[1:]) or [1],names=None)
        else:
            desired,channels = legacy_signals(source,i)
            if len(desired)!=rec['samples']:
                raise ValueError('Mismatched command length')
            columns,schema = decision_data(channels,desired,ticks,rec['lag_ms'],i,base,
                                           old['features']['action']['names'],servo=RIGHT not in old['features'],labels=labels)
        numeric = {k:_stats(v) for k,v in columns.items()}
        for key,spec in info['features'].items():
            if spec['dtype']!='video':
                continue
            new_key = SIM_DEPTH if key==DEPTH and rec.get('depth_source')=='simulator' else key
            schema[new_key] = spec
            numeric[new_key] = stat['stats'][key]
            target = video_path(dest,new_key,i)
            if key in old['features']:
                target.parent.mkdir(parents=True,exist_ok=True)
                copyfile(video_path(source,key,i),target)
            if not target.is_file():
                raise ValueError(f'Missing track: {target}')
        if features is not None and schema!=features:
            raise ValueError('Mixed schemas')
        features = schema
        path = data_path(dest,i)
        path.parent.mkdir(parents=True,exist_ok=True)
        write_rows(path,columns,schema)
        stat['stats'] = numeric
        for k in ('profile','sensor_rows','telemetry_codec'):
            rec.pop(k,None)
        rec.update(telemetry_hz=100,action_hz=100,windows=10)
        print('windowed',i,n,path.stat().st_size,flush=True)
        base += n
    if base!=info['total_frames']:
        raise ValueError('Frame count mismatch')
    info['features'] = features
    for name in ('episodes.jsonl','tasks.jsonl'):
        copyfile(src/name,meta/name)
    _rows(meta/'episodes_stats.jsonl',stats)
    _rows(meta/'coforobo.jsonl',records)
    (meta/'info.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--archive',type=Path)
    args = parser.parse_args()
    repack(args.source,args.dest,archive=args.archive)


if __name__=='__main__':
    main()
