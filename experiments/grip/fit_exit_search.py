"""Conservative policy improvement on physical exit branches, training only.

Keep the original output target for quiet successes, invalid states, and
cases without a successful alternative. Preserve the approach and other
poses through an ordinary supervised regularizer, never a deployment mask.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.check_physical_readout import changed_rows
from experiments.common.compress_net import Hand
from experiments.grip.exit_search import DIRECTIONS,HORIZON,evaluate,proposal
from experiments.grip.fine_features import fine
from experiments.common.finish_examples import calibration
from experiments.grip.fit_physical_readout import GROUPS,fit
from experiments.common.stable_review import load
from experiments.grip.train_compress import examples


def improvement(rows):
    if not rows or rows[0]['cleared']:
        return np.zeros(2)
    eligible = [r for r in rows if r['cleared'] and not r['failure'] and r['samples']==HORIZON]
    if not eligible:
        return np.zeros(2)
    # Filter out choices that failed to clear, even if they had low XY cost.
    return np.array(max(eligible,key=lambda r:r['reward'])['move'])


def inspect(folder,hand):
    path = folder/'exit1'
    meta = load(folder/'source.json')
    plan,record = [load(path/k) for k in ('plan.json','results.json')]
    if (meta['seed']!=record['seed'] or plan['seed']!=meta['seed'] or meta['seed']>=17452000
            or plan['hand']!=digest(hand) or plan['source']!=meta['world'] or plan['wrist']!=meta['wrist']
            or plan['probes']!=DIRECTIONS.tolist() or not record['training_only']):
        raise ValueError('Different training branch')
    status = dict(name=folder.name,seed=meta['seed'],prefix_failure=record['prefix_failure'],
                  extended_ms=plan['extended'],matched=False,improvement=False)
    if record['prefix_failure']:
        if record['rows']:
            raise ValueError('Unexpected trial beyond refusal')
        return status,None
    rows = record['rows']
    if ([r['name'] for r in rows]!=[f'probe{i}' for i in range(5)]+['proposal','repeat']
            or record['prefix_steps']!=plan['boundary'] or not record['exact_repeat']):
        raise ValueError('Incomplete training probes')
    np.testing.assert_array_equal([r['move'] for r in rows[:5]],DIRECTIONS)
    np.testing.assert_allclose(rows[5]['move'],proposal([r['reward'] for r in rows[:5]]),atol=1.e-10,rtol=0.)
    features = []
    for i,r in enumerate(rows):
        with np.load(path/(r['name']+'.npz')) as file:
            w = dict(file)
        stats = evaluate(w,r['failure'])
        if any(r[k]!=v for k,v in stats.items()):
            raise ValueError('Different physical reward')
        if i==0:
            control = w
        if len(w['qpos']):
            np.testing.assert_array_equal(control['qpos'][0],w['qpos'][0])
        for k in ('axes','nominal'):
            np.testing.assert_array_equal(control[k],w[k])
        if i==6:
            for k in control:
                np.testing.assert_array_equal(control[k],w[k])
            continue
        x = np.column_stack([w['hidden'],np.ones(len(w['hidden']))])
        features.append(x[w['gate']>.8])
    action = improvement(rows)
    status.update(matched=True,improvement=bool(action.any()),successful_probes=sum(r['cleared'] for r in rows[:6]),
                  baseline_clear=rows[0]['cleared'],baseline_reward=rows[0]['reward'],teacher_delta=action.tolist())
    if not any(len(x) for x in features):
        raise ValueError('Missing activation history')
    return status,dict(features=np.vstack(features),directions=control['axes'],correction=action)


@torch.no_grad()
def protect(folder,model,stroke):
    x,_,quiet = examples(folder,stroke,rollins=True,encoder=fine)
    values = np.vstack([quiet[::10],x[:900:3],x[1390:1500:2]])
    z = ((torch.tensor(values,dtype=torch.float32)-model.mean)/model.scale).clamp(-5,5)
    h = model.net[:-1](z).numpy()
    return model.pose(z[:,:22]).sigmoid().numpy()*np.column_stack([h,np.ones(len(h))])


def train(root,dest):
    torch.set_num_threads(1)
    base = root/'fine6/hand.pt'
    model = Hand(base).model
    stroke = calibration(root)[1]
    statuses,records,kept = [],[],[]
    for group in GROUPS:
        for i in ((0,3) if group=='ystroke' else range(4)):
            folder = root/(group+str(i))
            status,record = inspect(folder,base)
            print(status,flush=True)
            statuses.append(status)
            kept.append(protect(folder,model,stroke))
            if record is not None:
                records.append(record)
    if len(set(s['seed'] for s in statuses))!=len(statuses):
        raise ValueError('Repeated training seed')
    if not any(s['improvement'] for s in statuses):
        raise ValueError('No physical improvement labels; do not export a duplicate')
    quiet = np.vstack(kept)
    for row in records:
        row['quiet'] = quiet
    params = fit(records,penalty=.25,preserve=1.5)
    state = torch.load(base,weights_only=True,map_location='cpu')
    for name,value in [('net.4.weight',params[:-1].T),('net.4.bias',params[-1])]:
        state['model'][name][:7] += torch.tensor(value,dtype=torch.float32)/10.
    changes = changed_rows(torch.load(base,weights_only=True,map_location='cpu'),state)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    result = dict(training_only=True,base=digest(base),hand=digest(dest/'hand.pt'),changes=changes,rows=statuses,
                  protected_p95_mrad=float(np.percentile(abs(quiet @ params),95)),
                  labels=sum(s['improvement'] for s in statuses),reached=len(records))
    save(dest/'fit.json',result)
    print(result['labels'],result['reached'],result['protected_p95_mrad'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    train(**vars(args))
