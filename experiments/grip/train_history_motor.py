"""Compile history regressions and fit sensor trust on grouped out-of-fold errors.

Training and verification only. The reported static residual is not a physical
outcome. Export a product-to-angle map, not an object state or reference path.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_delta import weights
from experiments.grip.grasp_motor import angular
from experiments.grip.history_motor import Trust,LAGS
from experiments.grip.pair_feedback import Arms
from experiments.common.physical_readout import basis
from experiments.common.stable_review import load
from experiments.grip.stroke_observer_probe import estimate,FLOOR


def compile_head(x,y,seeds,mapping):
    w = weights(seeds)
    w /= w.sum()
    v = x.transpose(0,2,1,3).reshape(len(x),2,-1)
    center = np.einsum('n,nij->ij',w,y)
    mu = np.einsum('n,nij->ij',w,v)
    scale = np.maximum(np.sqrt(np.einsum('n,nij->ij',w,(v-mu)**2)),np.tile(FLOOR,len(LAGS)))
    z = ((v-mu)/scale).clip(-5.,5.)
    blocks = []
    for i,sign in enumerate((-1.,1.)):
        gram = z[:,i].T @ (w[:,None]*z[:,i])
        ridge = max(1.e-9,.01*np.trace(gram)/len(np.unique(seeds)))
        coef = np.linalg.solve(gram+ridge*np.eye(len(gram)),z[:,i].T @ (w[:,None]*(y[:,i]-center[i])))
        blocks.append(sign*np.einsum('kj,il->ijkl',np.vstack([coef,center[i]]),mapping))
    return mu,scale,mapping,np.stack(blocks).reshape(-1,7)


def crossfit(x,y,seeds):
    prediction = np.empty_like(y)
    for subset in np.array_split(np.random.default_rng(4137).permutation(np.unique(seeds)),5):
        held = np.isin(seeds,subset)
        prediction[held] = estimate(x,y,seeds,held,'memory')
    return prediction


def fit_trust(x,relative,predicted,seeds,params):
    mean,scale = [a.reshape(2,len(LAGS),68).transpose(1,0,2) for a in params[:2]]
    z = torch.tensor(((x[:,:1]-mean[:1])/scale[:1]).clip(-5.,5.),dtype=torch.float32)
    actual = torch.tensor(relative,dtype=torch.float32)
    estimate_xy = torch.tensor(predicted,dtype=torch.float32)
    prob = weights(seeds)
    prob /= prob.sum()
    net = Trust()
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    rng = np.random.default_rng(3967)
    # Directly minimise the static training residual. Shrink uncertain
    # corrections and do not provide pressure, an event label or a clock.
    for _ in range(900):
        idx = rng.choice(len(z),256,p=prob)
        score = net(z[idx]+torch.randn_like(z[idx])*.035)
        residual = actual[idx]-score[:,None]*estimate_xy[idx]
        loss = (residual.square().sum(1)+.012*score.square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = net.eval()(z).numpy()
    return net,scores


def train(root,cache,dest,gain,extra=None):
    if not 0.<gain<=1.:
        raise ValueError('Invalid correction gain')
    torch.manual_seed(39421)
    torch.set_num_threads(1)
    with np.load(cache) as data:
        mask = ~data['test']
        x,y,seeds,proj,rel,group = [data[k][mask] for k in ('x','y','seed','projection','relative','group')]
        manifest = data['manifest'][np.unique(group)]
        if (tuple(data['lags'])!=LAGS or np.intersect1d(seeds,data['seed'][~mask]).size or
                len(np.unique(seeds))!=34 or len(manifest)!=45 or seeds.max()>=10**9):
            raise ValueError('Different grouped training data')
    if extra:
        from experiments.grip.stroke_pool import pooled
        corpus = pooled(cache,extra)
        learn = ~corpus['teacher']&~corpus['test']
        x,y,seeds,proj,rel = [corpus[k][learn] for k in ('x','y','seed','projection','relative')]
        if len(np.unique(seeds))!=48 or len(x)!=12820:
            raise ValueError('Different learner-only set')
        del corpus
    base = root/'fine8'/'hand.pt'
    expected = load(base.parent/'fit.json')['sources'][:45]
    if list(manifest[:,0])!=expected:
        raise ValueError('Not the training groups of the frozen base model')
    arm = Arms()
    maps = []
    for name,_,signature,_ in manifest:
        p = Path(name)
        if digest(p/'labels.npz')!=signature:
            raise ValueError('Changed training states')
        with np.load(p/'labels.npz') as data:
            maps.append(basis(arm.model,data['desired'][load(p/'report.json')['prior']-1]))
    mapping = np.zeros((3,7))
    mapping[:2] = -np.mean(maps,axis=0).T
    params = compile_head(x,y,seeds,mapping)
    oof = crossfit(x,y,seeds)
    error = np.einsum('nhij,nhj->nhi',proj,oof-y)
    predicted = rel+error[:,1]-error[:,0]
    trust,scores = fit_trust(x,rel[:,:2],predicted[:,:2],seeds,params)
    # Check that product axes and signs reproduce the independent regression.
    # Duplicate a few train features as synthetic probes with unused labels.
    count = 50
    def joined(v):
        return np.concatenate([v,v[:count]])
    pred = estimate(joined(x),joined(y),np.r_[seeds,np.full(count,-1)],
                    np.arange(len(x)+count)>=len(x),'memory')
    read = x[:count].transpose(0,2,1,3).reshape(count,2,-1)
    points = np.random.default_rng(8571).normal(size=(count,2,3))
    output = angular(points,proj[:count],read,*params)
    check = points+np.einsum('nhij,nhj->nhi',proj[:count],pred)
    np.testing.assert_allclose(output,(check[:,1]-check[:,0]) @ mapping,rtol=0.,atol=1.e-8)
    dest.mkdir(exist_ok=False,parents=True)
    state = {k:torch.from_numpy(v) for k,v in zip(('mean','scale','translation','products'),params,strict=True)}
    state.update(history_motor=True,base=str(base),base_hash=digest(base),trust=trust.state_dict(),lags=LAGS,gain=gain)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(state,f)
    def rms(v):
        return float(np.sqrt(np.average(np.sum(v[:,:2]**2,axis=1),weights=weights(seeds))))
    report = dict(scope='training only; static trust fit on grouped predictions',seeds=np.unique(seeds).tolist(),
                  samples=len(x),cache=digest(cache),hand=digest(dest/'hand.pt'),base_hash=state['base_hash'],gain=gain,
                  raw_mm=rms(rel),full_mm=rms(rel-predicted),weighted_mm=rms(rel-scores[:,None]*predicted),
                  trust=np.percentile(scores,[5,50,95]).tolist())
    if extra:
        report.update(extra=digest(extra),learner_only=True)
    save(dest/'fit.json',report)
    print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','cache','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--gain',type=float,default=1.)
    p.add_argument('--extra',type=Path)
    train(**vars(p.parse_args()))
