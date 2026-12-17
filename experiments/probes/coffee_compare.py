"""Compare Native MuJoCo to complete, existing Warp waves on matched H2 tasks.

This never stages a Native trajectory into the training corpus. Run the native
arm with COFOROBO_SIM=native. Report process seconds separately from the wall
clock for workers operating concurrently.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic

from experiments.probes.coffee300 import SEED_START, candidates


def native(root: Path,ids: list[int]):
    import gc

    from coforobo.physics import backend
    from experiments.probes.bare_dataset_stream import run_cluster
    if backend()!='native':
        raise ValueError('Explicitly select COFOROBO_SIM=native for the reference run')
    root.mkdir(exist_ok=True,parents=True)
    for i in ids:
        path = root/f'case{i}.json'
        if path.exists():
            continue
        task, = candidates(i,1,root)
        start = monotonic()
        result = run_cluster(task)
        result['wall_s'] = monotonic()-start
        if result['status']=='cluster_error':
            raise RuntimeError(result['error'])
        with path.open('x') as out:
            json.dump(result,out,indent=2,allow_nan=False)
        print(i,round(result['wall_s'],2),flush=True)
        gc.collect()


def _summary(records,seconds):
    accepted = [r for r in records if r['status']=='ok']
    if any(r['status']=='cluster_error' for r in records):
        raise ValueError('A software error is not a physical failure')
    return dict(attempts=len(records),accepted=len(accepted),seconds=seconds,
                seconds_per_accepted=seconds/len(accepted) if accepted else None,
                failures=dict(Counter(r['reason'] for r in records if r['status']!='ok')),
                medians={k:median(r['metrics'][k] for r in accepted) for k in
                         ('peak_N','max_offset_mm','base_min_N','palm_share','spill')} if accepted else {})


def compare(root: Path,warp: Path,ids: list[int]):
    if not ids or len(ids)!=len(set(ids)):
        raise ValueError('Expected distinct candidate IDs')
    cpu,device = {},{}
    cpu_seconds = gpu_seconds = 0.
    for i in ids:
        run = json.loads((root/f'case{i}.json').read_text())
        row, = run.get('results',[run])
        if row['seed']!=SEED_START+i:
            raise ValueError('Native seed mismatch')
        cpu[i] = row
        cpu_seconds += run['wall_s']
    for path in sorted((warp/'waves').glob('*.json')):
        wave = json.loads(path.read_text())
        group = {r['seed']-SEED_START:r for r in wave['results']}
        if not group.keys()&cpu.keys():
            continue
        if not group.keys()<=cpu.keys() or group.keys()&device.keys() or len(group)!=wave['count']:
            raise ValueError('Select whole, non-overlapping, single-branch Warp waves')
        gpu_seconds += wave['seconds']
        device.update(group)
    if cpu.keys()!=device.keys():
        raise ValueError('Missing matched Warp episode')
    for i in ids:
        if cpu[i]['status']=='ok':
            ref = json.loads((Path(cpu[i]['dest'])/'result.json').read_text())
            if ref['physics']['engine']!='native' or not ref['diagnosis']['physical']:
                raise ValueError('Invalid native receipt')
        if device[i]['status']=='ok':
            info = json.loads((warp/'episodes'/device[i]['episode']/'result.json').read_text())
            if info['physics']['engine']!='mjlab' or not info['diagnosis']['physical']:
                raise ValueError('Invalid Warp receipt')
            if 'params' in cpu[i] and cpu[i]['status'] in ('ok','failed') and info['params']!=cpu[i]['params']:
                raise ValueError(f'Teacher parameters differ at {i}')
    return dict(native=_summary(cpu.values(),cpu_seconds),warp=_summary(device.values(),gpu_seconds),
                paired=[dict(seed=SEED_START+i,native=cpu[i]['status'],warp=device[i]['status']) for i in ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['native','compare'])
    parser.add_argument('--root',type=Path,default=Path('out/mjlab/native-comparison'))
    parser.add_argument('--warp',type=Path,default=Path('out/lerobot/coffee300-v1'))
    parser.add_argument('--start',type=int,default=19)
    parser.add_argument('--count',type=int,default=12)
    args = parser.parse_args()
    ids = list(range(args.start,args.start+args.count))
    if args.action=='native':
        native(args.root,ids)
    else:
        print(json.dumps(compare(args.root,args.warp,ids),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
