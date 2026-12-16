"""Offline clearance augmentation of train-conditioned motor regressors only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from coforobo.env.bare import BareStation
from coforobo.teacher.bare_labels import Chain, smooth

SOURCE=Path('out/student05/field08.npz')
ROOT=Path('out/student06')


def apply(data,delta,settle=0.):
    n=len(data['keys'][0])
    perm=np.random.default_rng(349).permutation(n)
    aug=np.zeros((n*10,45))
    aug[:len(delta),17:24]=delta
    chunks=aug.reshape(n,10,45)
    data['goals'][0]+=chunks[perm]
    prev=np.r_[np.zeros((1,45)),chunks[:-1,-1]]
    for i,lag in enumerate([0,0,*data['lags']]):
        data['keys'][0,:,i]+=prev[np.maximum(perm-lag,0)]
    if settle:
        smooth_returns(data,settle,perm)


def smooth_returns(data,settle,perm):
    # Smooth demonstration coefficients across the loaded hold and mat
    # touchdown. Transform all lagged keys consistently, before inference.
    from scipy.ndimage import gaussian_filter1d
    n=len(perm)
    t=np.arange(n*10)
    def band(lo,hi,a,b):
        return smooth((t-lo)/(hi-lo))*smooth((b-t)/(b-a))
    hold=band(2500,2550,2795,2820)
    land=band(3400,3460,3590,3700)
    for i,coef in enumerate(data['goals']):
        flat=coef[np.argsort(perm)].reshape(-1,45).astype(float)
        shift=(gaussian_filter1d(flat,10,axis=0)-flat)*hold[:,None]
        shift+=(gaussian_filter1d(flat,settle,axis=0)-flat)*land[:,None]
        coef+=shift.reshape(n,10,45)[perm]
        prev=np.r_[np.zeros((1,45)),shift[9::10][:-1]]
        for j,lag in enumerate([0,0,*data['lags']]):
            data['keys'][i,:,j]+=prev[np.maximum(perm-lag,0)]


def shift(chain,q,clearance,backoff,seat=0.,height=0.,slow=False):
    # Rise before the leading edge and keep the rim clear of the vertical
    # bracket on both insertion and withdrawal. Maintain the seated goal.
    t=np.arange(len(q))
    def band(lo,hi,a,b):
        return smooth((t-lo)/(hi-lo))*smooth((b-t)/(b-a))
    air=band(885,969,1120,1170)+band(2010,2060,2200,2280)
    back=band(990,1070,1120,1170)+band(2010,2060,2120,2190)
    hold=band(1090,1170,2010,2070)
    dx=-backoff*back-seat*hold
    dz=clearance*air+height*hold
    if slow:
        dx=-backoff*(band(990,1070,1110,1140)+band(2020,2060,2120,2190))-seat*hold
        dz=clearance*(band(885,969,1010,1080)+band(2060,2120,2200,2280))+height*band(1120,1150,1180,1210)
    delta=np.zeros_like(q)
    idx=(abs(dx)+abs(dz))>0
    pos,rot,_=chain.fk(q[idx])
    pos+=np.stack([dx[idx],dx[idx]*0.,dz[idx]],1)*.001
    val,mm,deg=chain.solve(q[idx],pos,rot)
    if max(mm.max(),deg.max())>.001:
        raise ValueError(f'Unreachable augmentation: {mm.max()} mm, {deg.max()} deg')
    delta[idx]=val-q[idx]
    return delta


def variants():
    info=Path('out/contact_rl/bare_dataset_single_100_meta/episodes/ep0000_s17950000_l0_f0/result.json')
    model,_=BareStation.from_record(json.loads(info.read_text())['domain']).build(fixed=True)
    chain=Chain(model)
    with np.load(SOURCE) as f:
        data=dict(f)
    inv=np.argsort(np.random.default_rng(349).permutation(len(data['keys'][0])))
    q=data['goals'][0,inv].reshape(-1,45)[:2300,17:24].astype(float)
    variants={'gentle':(2.,2.,0.,-.6,True),'gentle2':(2.,2.,0.,-1.25,True),
              'gentle3':(2.,2.,0.,0.,True),'wide':(2.5,4.,0.,-1.25,True)}
    for name,args in variants.items():
        if (ROOT/(name+'.npz')).exists():
            continue
        delta=shift(chain,q,*args)
        with (ROOT/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,delta=delta)
        print(name,args,float(np.max(abs(delta))),hashlib.sha256((ROOT/(name+'.npz')).read_bytes()).hexdigest())


if __name__=='__main__':
    variants()
