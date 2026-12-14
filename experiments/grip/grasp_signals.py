"""Append causal arm telemetry to the offline multi-pose calibration corpus."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.grip.grasp_motor import dynamics
from experiments.grip.grasp_window import SLICES
from experiments.common.stable_review import load


def history(q,dq,tau,touch,at):
    ids = at[:,None]-np.arange(1,51)
    if ids.min()<0 or ids.max()>=min(len(x) for x in (q,dq,tau,touch)):
        raise ValueError('Insufficient signal prefix')
    return dynamics(q[ids],dq[ids],tau[ids],touch[ids]).mean(1)


def collect(cache,dest):
    with np.load(cache) as data:
        corpus = dict(data)
    np.testing.assert_array_equal(corpus['times'],SLICES)
    rows = []
    for i,(name,source) in enumerate(zip(corpus['name'],corpus['source'],strict=True)):
        path = Path(name)
        if source=='teacher':
            at = load(path/'report.json')['prior']
            file = path/('labels.npz' if (path/'labels.npz').exists() else 'trajectory.npz')
        else:
            info = load(path/'initial.json')
            if info['domain']['seed']!=corpus['seed'][i] or 'intervention' in info:
                raise ValueError('Unmatched source')
            at = 45150+info['domain']['rgb_lag_ms']
            file = path/'packets.npz'
        with np.load(file) as data:
            row = history(data['q'],data['dq'],data['tau'],data['touch'],at+SLICES)
        np.testing.assert_array_equal(row[:,:,:47],corpus['x'][i])
        if not np.isfinite(row).all():
            raise ValueError('Invalid measurements')
        rows.append(row)
    corpus['x'] = np.stack(rows)
    with dest.open('xb') as f:
        np.savez_compressed(f,**corpus,parent_hash=digest(cache))
    print(len(rows),corpus['x'].shape,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    collect(args.cache,args.dest)
