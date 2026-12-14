"""Check grasp calibration throughout the free approach, not at a single instant.

Only training labels and diagnostic scores use body poses. The deployed output
is the original seven-motor linear head on filtered telemetry and robot FK.
Clock offsets index offline comparisons and are absent from exported inputs.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import CUT
from experiments.grip.grasp_motor import angular,channels
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load
from experiments.grip.train_grasp_motor import compile_head


SLICES = np.arange(-100,1001,25)


def history(q,tau,touch,at):
    ids = at[:,None]-np.arange(1,51)
    if ids.min()<0 or ids.max()>=min(len(x) for x in (q,tau,touch)):
        raise ValueError('Missing prior packets')
    return channels(q[ids],tau[ids],touch[ids]).mean(1)


def sample(arm,path,source,seed):
    if source=='teacher':
        start = load(path/'report.json')['prior']
        world = data = path/('labels.npz' if (path/'labels.npz').exists() else 'trajectory.npz')
    else:
        meta = load(path/'initial.json')
        if 'intervention' in meta or meta['domain']['seed']!=seed:
            raise ValueError('Altered record')
        start = 45150+meta['domain']['rgb_lag_ms']
        world,data = path/'world.npz',path/'packets.npz'
    at = start+SLICES
    with np.load(data) as d:
        q = d['q']
        x = history(q,d['tau'],d['touch'],at)
        joints = q[at-1]
    with np.load(world) as d:
        states = d['qpos'][at-1]
        load_n = d['tool_forces'][at-1,2,2]
    np.testing.assert_array_equal(joints[:,arm.order],states[:,arm.address])
    position,frame = [np.stack(items) for items in zip(*(arm.forward(v) for v in joints),strict=True)]
    rot = Rotation.from_quat(states[:,[4,5,6,3]]).inv().as_matrix()
    xyz = states[:,[53,54,55,60,61,62]].reshape(-1,2,3)
    points = 1000.*(np.einsum('nij,nhj->nhi',rot,xyz-states[:,None,:3])+arm.model.qpos0[:3])
    y = np.einsum('nhji,nhj->nhi',frame,points-position)
    return dict(name=str(path),source=source,seed=seed,position=position,frame=frame,x=x,y=y,
                actual=points[:,1]-points[:,0],force=load_n)


def collect(cache,dest):
    arm = Arms()
    with np.load(cache) as data:
        records = {k:data[k] for k in ('name','seed','x','y')}
    rows = []
    for i,name in enumerate(records['name']):
        path = Path(name)
        seed = int(records['seed'][i])
        if seed>=10**9:
            raise ValueError('Reserved seed')
        source = 'teacher' if seed<CUT else 'test'
        row = sample(arm,path,source,seed)
        zero = int(np.flatnonzero(SLICES==0)[0])
        np.testing.assert_allclose(row['x'][zero],records['x'][i,:,0],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(row['y'][zero],records['y'][i],atol=1.e-10,rtol=0.)
        rows.append(row)
        if source=='teacher' and (path/'source.json').exists():
            info = load(path/'source.json')
            if info['seed']!=seed:
                raise ValueError('Changed learner seed')
            if info.get('hand'):
                learner = sample(arm,Path(info['source']),'learner',seed)
                for key in ('x','y','position','frame'):
                    np.testing.assert_array_equal(row[key][:zero+1],learner[key][:zero+1])
                rows.append(learner)
    with dest.open('xb') as f:
        np.savez_compressed(f,**{k:np.stack([r[k] for r in rows]) for k in rows[0]},times=SLICES)
    print(len(rows),'records',flush=True)


def calibrate(data,original,kind):
    mask = (data['seed']<CUT)&(data['source']!='test')
    valid = mask[:,None]&(data['force']<.5)
    seq,t = np.where(valid)
    # One vote per independent training seed over all its states and variants.
    params = compile_head(data['x'][seq,t],data['y'][seq,t],data['seed'][seq],
                          original['translation'].numpy(),kind)
    return params,len(seq)


def diagnostics(data,params):
    ids = data['source']=='test'
    if ids.sum()!=8 or not np.array_equal(ids,data['seed']>=CUT):
        raise ValueError('Different split')
    # Only for diagnostics: undo the fixed training projection to express
    # prediction error in millimetres. Inference uses only angular outputs.
    residual = angular(data['position'][ids],data['frame'][ids],data['x'][ids],*params)
    estimated = (residual @ np.linalg.pinv(params[2]))[:,:,:2]
    error = estimated-data['actual'][ids,:,:2]
    valid = data['force'][ids]<.5
    norms = np.linalg.norm(error,axis=-1)
    result = []
    for start,stop in [(-100,0),(0,200),(200,400),(400,600),(600,800),(800,1001)]:
        include = valid&(SLICES>=start)&(SLICES<stop)
        if not include.any():
            continue
        values = norms[include]
        result.append(dict(window=[start,stop],count=len(values),rms_mm=float(np.mean(values**2)**.5),
                           p95_mm=float(np.percentile(values,95)),bias_mm=error[include].mean(0).tolist()))
    return result


def train(root,cache,dest,kind):
    source = root/'gdelta1/hand.pt'
    state = torch.load(source,map_location='cpu',weights_only=True)
    with np.load(cache) as f:
        data = dict(f)
    np.testing.assert_array_equal(data['times'],SLICES)
    keys = ('mean','scale','translation','products')
    before = diagnostics(data,[state[k].numpy() for k in keys])
    params,n = calibrate(data,state,kind)
    after = diagnostics(data,params)
    state.update({k:torch.from_numpy(v) for k,v in zip(keys,params,strict=True)})
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    stats = dict(kind=kind,training_rows=n,training_seeds=sorted(set(data['seed'][data['seed']<CUT].tolist())),
                 source=digest(source),hand=digest(dest/'hand.pt'),cache=digest(cache),before=before,after=after)
    save(dest/'fit.json',stats)
    for a,b in zip(before,after,strict=True):
        print(a['window'],a['count'],'RMS mm',round(a['rms_mm'],3),round(b['rms_mm'],3),
              'bias',np.round(a['bias_mm'],3),np.round(b['bias_mm'],3),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('--fit',type=Path)
    p.add_argument('--kind',choices=('skin','fusion'),default='fusion')
    args = p.parse_args()
    if args.fit:
        train(args.root,args.cache,args.fit,args.kind)
    else:
        collect(args.root/'graspdelta1.npz',args.cache)
