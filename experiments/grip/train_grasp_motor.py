"""Compile two learned hand calibrations into one joint-space feedback head.

Only training knows the tool offsets and precontact intervals. The deployed
weight file contains no sample records, object coordinates or IK routines.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import NOMINAL
from experiments.grip.grasp_delta import CUT,weights,predict
from experiments.grip.grasp_motor import Confidence,channels,angular
from experiments.grip.pair_feedback import Arms
from experiments.common.physical_readout import basis
from experiments.common.stable_review import load


def compile_head(x,y,seeds,mapping,kind):
    if kind not in ('skin','fusion') or len(x)!=len(seeds) or not np.all(seeds<CUT):
        raise ValueError('Require training grasps only')
    w = weights(seeds)
    w /= w.sum()
    floor = np.repeat([.0002,.015,.05],[7,7,33])
    mean = np.einsum('n,nij->ij',w,x)
    scale = np.maximum(np.sqrt(np.einsum('n,nij->ij',w,(x-mean)**2)),floor)
    center = np.einsum('n,nij->ij',w,y)
    blocks = []
    for i,sign in enumerate((-1.,1.)):
        z = ((x[:,i]-mean[i])/scale[i]).clip(-5.,5.)
        if kind=='skin':
            z[:,:14] = 0.
        z *= np.sqrt(w[:,None])
        kernel = z @ z.T
        ridge = max(1.e-10,.05*np.trace(kernel)/len(np.unique(seeds)))
        coef = z.T @ np.linalg.solve(kernel+ridge*np.eye(len(w)),np.sqrt(w[:,None])*(y[:,i]-center[i]))
        blocks.append(sign*np.einsum('kj,il->ijkl',np.vstack([coef,center[i]]),mapping))
    products = np.stack(blocks).reshape(-1,7)
    return mean,scale,mapping,products


def supervision(path):
    # Confidence examples: training-only labels around actual approach and
    # non-contact/pressure, evaluated from precisely preceding telemetry.
    if (path/'labels.npz').exists():
        stamp = load(path/'report.json')
        file = path/'labels.npz'
        key = 'actor_input'
    else:
        stamp = load(path/'report.json')
        file = path/'trajectory.npz'
        key = 'nominal_prefix'
    start = stamp['prior']
    with np.load(file) as data:
        obs = channels(data['q'],data['tau'],data['touch'])
        at = np.arange(60,len(obs),10)
        avg = obs[at[:,None]-np.arange(1,51)].mean(1).reshape(len(at),-1)
        goals = data['desired'][:,NOMINAL]
        if key in data:
            goals[:start] = data[key][:,NOMINAL]
        force = data['tool_forces'][:,2,2]
        positive = (at>=start+50)&(at<start+800)&(force[at-1]<.5)
        negative = (at<start-100)|(at>start+1020)|(force[at-1]>.5)
        return np.column_stack((goals[at],avg)),positive,negative


def train_confidence(paths):
    samples = [supervision(p) for p in paths]
    x,pos,neg = [np.concatenate(v) for v in zip(*samples,strict=True)]
    if np.any(pos&neg):
        raise ValueError('Ambiguous labels')
    features = torch.tensor(x,dtype=torch.float32)
    model = Confidence()
    floor = np.r_[np.repeat([.008,.02,.004,.01],[1,7,7,7]),np.tile(np.repeat([.002,.03,.35],[7,7,33]),2)]
    model.mean.copy_(torch.tensor(x[pos].mean(0)))
    model.scale.copy_(torch.tensor(np.maximum(x[pos].std(0),floor)))
    positive = torch.tensor(np.flatnonzero(pos))
    negative = torch.tensor(np.flatnonzero(neg))
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    labels = torch.repeat_interleave(torch.tensor([1.,0.]),128)
    for _ in range(1200):
        ids = torch.cat([pool[torch.randint(len(pool),(128,))] for pool in (positive,negative)])
        logits = model(features[ids]+torch.randn(256,116)*model.scale*.03)
        loss = F.binary_cross_entropy_with_logits(logits,labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        prob = model(features).sigmoid().numpy()
    return model,dict(positive=int(pos.sum()),negative=int(neg.sum()),
                      train_missed=int((prob[pos]<.5).sum()),train_false=int((prob[neg]>.5).sum()))


def train(root,cache,dest,kind,gain):
    torch.manual_seed(139054)
    torch.set_num_threads(1)
    with np.load(cache) as data:
        mask = data['seed']<CUT
        x,y,seeds,rot,points,names = [data[k][mask] for k in ('x','y','seed','rotation','points','name')]
    if not 0.<gain<=.1 or len(np.unique(seeds))<20:
        raise ValueError('Invalid gain or undersized collection')
    folders = [Path(p) for p in names]
    # Single constant angular projection averaged over training postures only.
    model = Arms().model
    maps = []
    for p in folders:
        stats = load(p/'report.json')
        with np.load(p/('labels.npz' if (p/'labels.npz').exists() else 'trajectory.npz')) as w:
            maps.append(basis(model,w['desired'][stats['prior']-1]))
    mapping = np.zeros((3,7))
    mapping[:2] = -np.mean(maps,axis=0).T
    params = compile_head(x[:,:,0],y,seeds,mapping,kind)
    # Verify the algebraic folding against offline targets, not another trajectory.
    local = predict(x,y,seeds,np.ones(len(x),bool),kind)
    wrist = points-np.einsum('nhij,nhj->nhi',rot,y)
    predicted = wrist+np.einsum('nhij,nhj->nhi',rot,local)
    angles = angular(wrist,rot,x[:,:,0],*params)
    np.testing.assert_allclose(angles,(predicted[:,1]-predicted[:,0]) @ mapping,atol=1.e-9,rtol=0.)
    confidence,stats = train_confidence(folders)
    base = root/'fine6/hand.pt'
    state = {k:torch.from_numpy(v) for k,v in zip(('mean','scale','translation','products'),params,strict=True)}
    state.update(grasp_motor=True,confidence=confidence.state_dict(),base=str(base),base_hash=digest(base),gain=gain)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    result = dict(kind=kind,gain=gain,training_seeds=sorted(set(seeds.tolist())),grasps=len(x),
                  cache=digest(cache),hand=digest(dest/'hand.pt'),**stats)
    save(dest/'fit.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','cache','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--kind',choices=('skin','fusion'),default='fusion')
    p.add_argument('--gain',type=float,default=.035)
    args = p.parse_args()
    train(**vars(args))
