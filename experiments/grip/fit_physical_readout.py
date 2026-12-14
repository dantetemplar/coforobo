"""One shared angular readout distilled from paired local physical returns.

The 14 per-scene directions and outcomes exist only in this offline optimizer.
Deployment changes the last affine layer of FinePress, not the architecture.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.grip.fine_features import fine
from experiments.common.finish_examples import calibration
from experiments.common.physical_readout import LENGTH,PROBES,reward,update
from experiments.common.stable_review import load
from experiments.grip.train_compress import examples


GROUPS = ('wstroke','hstroke','dstroke','ystroke')


def inspect(folder,model):
    path = folder/'slope2'
    meta = load(folder/'source.json')
    plan,report = (load(path/f) for f in ('plan.json','results.json'))
    if (plan['seed']!=meta['seed'] or plan['seed']!=report['seed'] or plan['seed']>=17452000
            or plan['hand']!=digest(model) or plan['wrist']!=meta['wrist'] or plan['source']!=meta['world']
            or plan['probes']!=PROBES.tolist() or not report['training_only'] or not report['exact_repeat']):
        raise ValueError('Different physical experiment')
    rows = report['rows']
    if [r['name'] for r in rows]!=[f'probe{i}' for i in range(5)]+['proposal','repeat']:
        raise ValueError(f'Incomplete differences: {folder}')
    records = []
    for r in rows:
        with np.load(path/(r['name']+'.npz')) as file:
            w = dict(file)
        score,point = reward(w,r['failure'])
        if point is None or score!=r['reward'] or point.tolist()!=r['position_mm'] or r['samples']!=LENGTH:
            raise ValueError('Unverified or infeasible physical return')
        if records:
            for k in ('nominal','directions'):
                np.testing.assert_array_equal(w[k],records[0][k])
            np.testing.assert_array_equal(w['qpos'][0],records[0]['qpos'][0])
        records.append(w)
    for k in records[0]:
        np.testing.assert_array_equal(records[0][k],records[-1][k])
    np.testing.assert_array_equal([r['move_mm'] for r in rows[:5]],PROBES)
    positions = np.array([r['position_mm'] for r in rows[:5]])
    jac,move = update(positions)
    np.testing.assert_allclose(move,rows[5]['move_mm'],rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(jac,report['jacobian'],rtol=0.,atol=1.e-10)
    # Reject downhill changes, not their data. Preserve them with a zero
    # update in the fit. Use every measured probe's hidden features so that
    # responding to the residual doesn't immediately reverse the correction.
    positive = rows[5]['reward']>rows[0]['reward']
    correction = move if positive else np.zeros(2)
    xs = []
    for w in records[:-1]:
        z = np.column_stack((w['hidden'],np.ones(len(w['hidden']))))
        xs.append(z[w['gate']>.8])
    return dict(name=folder.name,seed=meta['seed'],features=np.vstack(xs),directions=w['directions'],
                correction=correction,jac=jac,point=positions[0],baseline=rows[0]['reward'],proposal=rows[5]['reward'])


@torch.no_grad()
def regularize(folder,model,stroke):
    # Preserve pressure, release, and idle decisions of the base model.
    x,_,quiet = examples(folder,stroke,rollins=True,encoder=fine)
    values = np.vstack([x[390:1500:4],quiet[::8]])
    z = ((torch.tensor(values,dtype=torch.float32)-model.mean)/model.scale).clamp(-5,5)
    features = model.net[:-1](z).numpy()
    activation = model.pose(z[:,:22]).sigmoid().numpy()
    return activation*np.column_stack([features,np.ones(len(features))])


def fit(cases,penalty=.08,preserve=.12):
    gram = np.eye(97)*penalty
    cross = np.zeros((97,7))
    for row in cases:
        x = row['features']
        quiet = row['quiet']
        target = row['directions'] @ row['correction']
        gram += (x.T @ x)/len(x)+preserve*(quiet.T @ quiet)/len(quiet)
        cross += np.outer(x.mean(0),target)
    return np.linalg.solve(gram,cross)


def estimate(case,weights):
    action = case['features'].mean(0) @ weights
    xy = np.linalg.pinv(case['directions']) @ action
    return float(np.linalg.norm(case['point']+case['jac'] @ xy))


def train(root,dest):
    torch.set_num_threads(1)
    path = root/'fine6/hand.pt'
    model = Hand(path).model
    stroke = calibration(root)[1]
    cases = []
    for prefix in GROUPS:
        for i in ((0,3) if prefix=='ystroke' else range(4)):
            folder = root/(prefix+str(i))
            row = inspect(folder,path)
            row['quiet'] = regularize(folder,model,stroke)
            cases.append(row)
    if len(set(r['seed'] for r in cases))!=len(cases):
        raise ValueError('Do not count repeated scenes')
    params = fit(cases)
    rows = []
    for r in cases:
        prior = fit([s for s in cases if s['seed']!=r['seed']])
        row = dict(name=r['name'],seed=r['seed'],baseline=r['baseline'],proposal=r['proposal'],
                   mean_offset_mm=float(np.linalg.norm(r['point'])),linearized_fit_mm=estimate(r,params),
                   linearized_leave_one_out_mm=estimate(r,prior),
                   late_delta_p95_mrad=float(np.percentile(abs(r['quiet'] @ params),95)))
        print(row,flush=True)
        rows.append(row)
    state = torch.load(path,weights_only=True,map_location='cpu')
    weights = state['model']
    for name,value in [('net.4.weight',params[:-1].T),('net.4.bias',params[-1])]:
        weights[name][:7] += torch.tensor(value,dtype=torch.float32)/10.
    model.load_state_dict(weights)
    if not np.isfinite(params).all():
        raise ValueError('Invalid readout')
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    report = dict(base=digest(path),hand=digest(dest/'hand.pt'),training_only=True,rows=rows,
                  description='physics-guided paired local differences; LOO is linearized, not physical')
    save(dest/'fit.json',report)
    print({k:np.median([r[k] for r in rows]) for k in ('mean_offset_mm','linearized_fit_mm',
                                                       'linearized_leave_one_out_mm','late_delta_p95_mrad')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    train(**vars(args))
