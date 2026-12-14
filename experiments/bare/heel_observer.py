"""Can a causal sensor history identify heel unloading after the press?

Supervise a static load estimate on older learner records only. Include failed
traces, exclude reserved stroke scenes. No contact or object state is a feature.
This test does not send corrections to the robot and has no episode credit.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import weights
from experiments.common.stable_review import load


def average(x,at,width):
    if width<=0 or at.min()<width or at.max()>len(x):
        raise ValueError('Missing causal signal')
    total = np.cumsum(x,axis=0,dtype=np.float64)
    total = np.concatenate((np.zeros_like(total[:1]),total))
    return (total[at]-total[at-width])/width


def read(folder):
    meta = load(folder/'initial.json')
    n = load(folder/'prefix.json')['samples']
    if ('intervention' in meta or meta['domain']['pulse'] or meta['scope']!='full-development'
            or meta['domain']['seed']>=10**9 or n<52500):
        raise ValueError('Not a late development record')
    at = np.arange(34500,n,20)
    with np.load(folder/'packets.npz') as sensor:
        motors = np.column_stack([sensor[k][:,np.r_[14:22,31:38]] for k in ('q','dq','tau')])
        touch = sensor['touch'][:,0]
    with np.load(folder/'world.npz') as w:
        loads = np.column_stack((w['heel_n'],w['base_n']))
    if not len(motors)==len(touch)==len(loads)==n:
        raise ValueError('Different stream lengths')
    # Query i sees through packet i-1. Compare to prior forces ending at i-2,
    # consistent with the physical readout latency, not a future reaction.
    channels = [np.column_stack([average(v,at,width) for width in (20,150,500)]) for v in (motors,touch)]
    target = average(loads,at-1,20)
    return dict(name=folder.name,seed=meta['domain']['seed'],motors=channels[0],skin=channels[1],
                fused=np.column_stack(channels),target=target,at=at,steps=n,
                source=[digest(folder/name) for name in ('world.npz','packets.npz')])


def regression(records,mode):
    x,y = [np.concatenate([r[k] for r in records]) for k in (mode,'target')]
    seed = np.concatenate([np.full(len(r['at']),r['seed']) for r in records])
    w = weights(seed)
    w /= w.sum()
    mu = w @ x
    scale = np.maximum(np.sqrt(w @ (x-mu)**2),1.e-5)
    z = ((x-mu)/scale).clip(-5.,5.)
    gram = z.T @ (w[:,None]*z)
    coef = np.linalg.solve(gram+.001*np.eye(len(gram)),z.T @ (w[:,None]*(y-w @ y)))
    return lambda v: ((v-mu)/scale).clip(-5.,5.) @ coef+w @ y


def study(root):
    reserved = {load(root/f'{k}stroke{i}/source.json')['seed'] for k in 'nmo' for i in range(4)}
    training = []
    for path in sorted(root.glob('*/prefix.json')):
        folder = path.parent
        if not (folder/'packets.npz').exists() or not (folder/'initial.json').exists():
            continue
        meta = load(folder/'initial.json')
        if 'intervention' in meta or meta.get('scope')!='full-development':
            continue
        seed = meta['domain']['seed']
        if seed<17743000 and seed not in reserved and load(path)['samples']>=52500:
            training.append(read(folder))
    seeds = sorted({r['seed'] for r in training})
    if not training or set(seeds)&reserved:
        raise ValueError('Invalid split')
    models = {k:regression(training,k) for k in ('motors','skin','fused')}
    rows = []
    for name in ['refinery1_0','refinery1_1','refinery1_2','refinery1_3','repeat8_1','repeat8_2']:
        sample = read(root/name)
        truth = sample['target']
        if sample['seed'] in seeds or sample['steps']<60000:
            raise ValueError('Expected separate complete-duration records')
        late = sample['at']>=52000
        final = sample['at']>=sample['steps']-500
        unloaded = late & (truth[:,0]<=.1)
        stats = {}
        for k,model in models.items():
            y = model(sample[k])
            stats[k] = dict(late_mae_N=np.abs(y[late]-truth[late]).mean(0).tolist(),
                            heel_last_N=float(y[final,0].mean()),
                            heel_when_low_N=float(y[unloaded,0].mean()) if unloaded.any() else None,
                            warned_low=int(((y[:,0]<1.) & unloaded).sum()),
                            false_low=int(((y[:,0]<1.) & late & (truth[:,0]>2.)).sum()))
        row = dict(name=name,seed=sample['seed'],hashes=sample['source'],late_windows=int(late.sum()),
                   low_windows=int(unloaded.sum()),heel_last_N=float(truth[final,0].mean()),models=stats)
        print(name,row['low_windows'],round(row['heel_last_N'],2),
              [(k,round(v['heel_last_N'],2),v['warned_low'],v['false_low']) for k,v in stats.items()],flush=True)
        rows.append(row)
    return dict(scope='late load estimates only; 20 ms windows; not a feedback result',training_seeds=seeds,
                training={r['name']:r['source'] for r in training},records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = study(args.root)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Changed heel diagnosis')
    else:
        save(args.dest,result)
