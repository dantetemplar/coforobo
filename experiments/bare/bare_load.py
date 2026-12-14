"""Offline observability of support on the open fork, with the bare grasp.

Only preceding packets enter the regressions. Use the actual fork reactions as
labels; never infer dose completion, reward mass or send this probe to Actor.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.bare.heel_observer import average,regression
from experiments.common.stable_review import load


def collect(folder):
    info = load(folder/'initial.json')
    seed = info['domain']['seed']
    if (seed>=10**9 or info['domain']['pulse'] or 'intervention' in info or
            info['scope'] not in ('heel-free-prefix','heel-free-turn')):
        raise ValueError('Not an ordinary bare-tool recording')
    with np.load(folder/'world.npz') as data:
        normal = data['fork_n']
        pads = data['fork_pads_n']
        np.testing.assert_allclose(pads.sum(1),normal,rtol=0.,atol=1.e-7)
        last = min(len(normal),20800)
    at = np.arange(10500,last,10)
    if not len(at):
        return dict(seed=seed,name=folder.name,at=at)
    with np.load(folder/'packets.npz') as p:
        motor = np.column_stack([p[k][:last,np.r_[14:22,31:38]] for k in ('q','dq','tau')])
        skin = p['touch'][:last,0]
    def history(samples):
        return np.hstack([average(samples,at,width) for width in (10,50,200)])
    arm,touch = history(motor),history(skin)
    # Packet i-1 latches the load from integration i-2. Exclude both the
    # current unissued step and anything newer than that last latched sample.
    label = average(np.column_stack([normal,pads[:,0]-pads[:,1]]),at-1,10)
    return dict(seed=seed,name=folder.name,at=at,target=label,motor=arm,skin=touch,
                fused=np.hstack([arm,touch]),world=digest(folder/'world.npz'),packets=digest(folder/'packets.npz'))


def study(root):
    training = [collect(root/f'{group}{i}') for group in ('fork','clear') for i in range(4)]
    held = [collect(root/f'{group}{i}') for group in ('replica','turn') for i in range(4)]
    if len({r['seed'] for r in training+held})!=16:
        raise ValueError('Duplicate calibration seed')
    models = {k:regression(training,k) for k in ('motor','skin','fused')}
    records = []
    for r in held:
        at = r['at']
        row = dict(name=r['name'],seed=r['seed'],windows=len(at))
        if len(at):
            y = r['target']
            peak = int(y[:,0].argmax())
            late = at>=12000
            row.update(world=r['world'],packets=r['packets'],peak_N=float(y[peak,0]),
                       last_N=float(y[-1,0]),models={})
            for k,model in models.items():
                pred = model(r[k])
                err = abs(pred-y)
                row['models'][k] = dict(mae_N=err.mean(0).tolist(),at_peak_N=float(pred[peak,0]),
                                        last_N=float(pred[-1,0]),
                                        seated_mae_N=float(err[late,0].mean()) if late.any() else None)
            print(r['name'],len(y),'last',round(row['last_N'],3),
                  [(k,round(v['mae_N'][0],3),round(v['last_N'],3)) for k,v in row['models'].items()],flush=True)
        records.append(row)
    return dict(scope='packet-only static fit; 10 ms averaged normal and pad imbalance, no action',
                training=[dict(name=r['name'],seed=r['seed'],world=r['world'],packets=r['packets']) for r in training],
                held=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = study(args.root)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Different fork observability')
    else:
        save(args.dest,result)
