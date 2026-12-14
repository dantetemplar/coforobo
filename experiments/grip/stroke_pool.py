"""Calibrate hand deflection also on earlier autonomous roll-ins, including failures.

Do not turn commands on these roll-ins into supervision. Supervisor labels
are the offsets inside each physical grasp, not the actions of failed trials.
All previously held-out pressure resets stay excluded, even other versions.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load
from experiments.grip.stroke_observation import gather,LAGS
from experiments.grip.stroke_observer_probe import estimate,summary,REGIONS

CUTOFF = 17588003  # fixed development range ending at tracking


def include(meta,samples,held):
    domain = meta['domain']
    seed = domain['seed']
    return (0<=seed<=CUTOFF and seed not in held and not domain['pulse'] and 'intervention' not in meta
            and meta['scope']=='full-development' and samples>45150+domain['rgb_lag_ms'])


def collect(root,parent,dest):
    with np.load(parent) as d:
        held = set(d['seed'][d['test']])
        previous = set(d['manifest'][:,1])
        if len(held)!=12 or tuple(d['lags'])!=LAGS:
            raise ValueError('Different test split')
    rows = []
    manifest = []
    arm = Arms()
    for path in sorted(root.glob('*/initial.json')):
        folder = path.parent
        if not (folder/'packets.npz').exists() or not (folder/'prefix.json').exists():
            continue
        meta = load(path)
        stats = load(folder/'prefix.json')
        if 'domain' not in meta or 'scope' not in meta or not include(meta,stats['samples'],held):
            continue
        world = digest(folder/'world.npz')
        if world in previous:
            continue
        previous.add(world)
        domain = meta['domain']
        info = dict(seed=domain['seed'],world=world,teacher_from_ms=45150+domain['rgb_lag_ms'])
        row = gather(arm,folder,False,info)
        row['group'] = np.full(len(row['seed']),len(rows))
        rows.append(row)
        manifest.append([folder.name,world,digest(folder/'packets.npz'),str(stats['failure'])])
        print(folder.name,info['seed'],len(row['x']),stats['failure'],flush=True)
    with dest.open('xb') as f:
        np.savez_compressed(f,manifest=np.asarray(manifest),parent=digest(parent),lags=LAGS,
                            **{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})


def pooled(parent,extra):
    with np.load(parent) as d,np.load(extra) as e:
        if str(e['parent'])!=digest(parent) or tuple(e['lags'])!=LAGS or tuple(d['lags'])!=LAGS:
            raise ValueError('Incompatible sensor data')
        if np.intersect1d(d['seed'][d['test']],e['seed']).size or e['teacher'].any() or e['seed'].max()>CUTOFF:
            raise ValueError('Additional records must be earlier training-only roll-ins')
        if np.intersect1d(d['manifest'][:,1],e['manifest'][:,1]).size:
            raise ValueError('Repeated world trace')
        records = {k:np.concatenate([d[k],e[k]]) for k in ('x','y','relative','projection','pressure','seed','offset','teacher')}
        records.update(test=np.r_[d['test'],np.zeros(len(e['seed']),bool)],
                       original=np.arange(len(records['seed']))<len(d['seed']))
    return records


def compare(parent,extra):
    data = pooled(parent,extra)
    original,test,teacher,seed = [data[k] for k in ('original','test','teacher','seed')]
    models = {}
    for name,group in [('original',original),('experts',teacher),('all',np.ones_like(test)),('learners',~teacher)]:
        use = test|group
        train = use&~test
        pred = estimate(data['x'][use],data['y'][use],seed[use],test[use],'memory')
        error = np.einsum('nhij,nhj->nhi',data['projection'][test],pred-data['y'][test])[:,:,:2]
        scores = {}
        for label,(a,b) in REGIONS.items():
            mask = test&~teacher&(data['offset']>=a)&(data['offset']<b)
            scores[label] = summary(error[mask[test]],data['relative'][mask,:2],seed[mask],data['pressure'][mask])
        models[name] = dict(seeds=len(np.unique(seed[train])),samples=int(train.sum()),scores=scores)
        print(name,models[name]['seeds'],models[name]['samples'],[round(r['relative_rms'],4) for r in scores.values()],flush=True)
    return dict(scope='offline relative error, matched test roll-ins only',parent=digest(parent),extra=digest(extra),
                tests=np.unique(seed[test]).tolist(),models=models)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','parent','extra','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    if not args.check:
        collect(args.root,args.parent,args.extra)
    result = compare(args.parent,args.extra)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different pooled results')
    else:
        save(args.dest,result)
