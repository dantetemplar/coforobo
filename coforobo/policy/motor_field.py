"""Visual BC as an unordered field of local motor regressors. No simulation imports."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def register(images,centers,templates):
    """Generic stereo patch registration; no mask, pose solver or object model."""
    features=[]
    scores=[]
    for image,(y,x),ref in zip(images,centers,templates,strict=True):
        half=len(ref)//2
        crop=image[y-half:y+half,x-half:x+half]
        if crop.shape!=ref.shape or crop.dtype!=np.uint8:
            raise ValueError('Expected rectified grayscale stereo pair')
        w=np.eye(2,3,dtype=np.float32)
        for blur in (9,3):
            cc,w=cv2.findTransformECC(ref,crop,w,cv2.MOTION_EUCLIDEAN,(3,40,1.e-6),np.empty((0,0),np.uint8),blur)
        delta=w@np.array([half,half,1.])-half
        features.append([*delta,np.rad2deg(w[1,0])])
        scores.append(cc)
    code=np.mean(features,axis=0)
    if not np.isfinite(code).all():
        raise ValueError('Invalid image displacement')
    return code,min(scores)


def polynomial(x):
    i,j=np.triu_indices(3)
    return np.concatenate([np.ones_like(x[...,:1]),x,x[...,i]*x[...,j]],axis=-1)


def visual_features(w,images,*,blind=False):
    code,quality=register(images,w['centers'],w['templates'])
    z=polynomial(np.zeros(3) if blind else (code-w['mean'])/w['scale'])
    if 'secondary' in w:
        other,second=register(images,w['secondary'],w['patches'])
        v=(other[:2]-w['shift'])/w['spread']
        z=np.r_[z,np.zeros(2) if blind else v]
        quality=min(quality,second)
    if 'third' in w:
        # Left eye only, selected on training labels for the right hand.
        other,third=register(images[:1],w['third'],w['third_patch'])
        z=np.r_[z,np.zeros(2) if blind else (other[:2]-w['third_shift'])/w['third_spread']]
        quality=min(quality,third)
    return z,quality


class MotorField:
    """Conditioned action values at learned proprioceptive keys, queried at 10 Hz."""
    def __init__(self,path: Path):
        with np.load(path,allow_pickle=False) as f:
            self.weights={k:f[k] for k in f.files}
        self.order=self.weights['order']
        self.lags=self.weights.get('lags',np.zeros(0,dtype=int))
        self.memory=[]
        self.offset=np.zeros(45)
        self.gain=float(self.weights.get('center_gain',0.))
        self.ready=False

    def observe(self,images,*,blind=False):
        z,quality=visual_features(self.weights,images,blind=blind)
        self.visual_code=z.copy()
        self.condition(z)
        return quality

    def condition(self,z):
        w=self.weights
        self.keys=np.tensordot(z,w['keys'],axes=1)
        self.goals=np.tensordot(z,w['goals'],axes=1)
        if 'center_R' in w:
            self.center=np.tensordot(z,w['center_R'],axes=1)
        self.ready=True

    def act(self,previous,sensed):
        if not self.ready:
            raise RuntimeError('No delivered stereo observation')
        # Keys are unordered. Re-evaluate the neighbourhood using the applied
        # motor goal and delayed encoder readings, not an episode step counter.
        q=sensed[self.order]
        # Match on the demonstrated command, without this policy's own
        # centring offset, so the correction cannot change the neighbourhood.
        previous=np.asarray(previous,dtype=float)-self.offset
        # Own command history at fixed lags (memory, not a clock): a static
        # hold is otherwise indistinguishable from its start.
        self.memory.append(previous.copy())
        error=(self.keys[:,0]-previous)**2+.04*(self.keys[:,1]-q)**2
        for j,lag in enumerate(self.lags):
            past=self.memory[max(0,len(self.memory)-1-int(lag))]
            error=error+.25*(self.keys[:,2+j]-past)**2
        d=error.sum(1)
        self.nearest=int(d.argmin())
        d-=d.min()
        w=np.exp(-d/1.e-6)
        w/=w.sum()
        goals=np.tensordot(w,self.goals,axes=1)
        coupling=self.weights.get('coupling')
        if coupling is not None:
            # Learned linear feedback between the measured left arm and the
            # right arm goals (training-time augmentation), no runtime solver.
            source=self.weights['coupling_from']
            target=self.weights['coupling_to']
            error=q[source][None]-self.keys[:,1][:,source]
            correction=np.einsum('k,kij,kj->i',w,coupling,error)
            goals[:,target]+=correction
        self.stiffness=0.
        self.task=None
        if 'center_mask' in self.weights:
            goals+=self.centre(w,q)
            p=self.weights
            # Impedance output: request the reflexes only near the tamp.
            if float(w@p['center_mask'])>=.5:
                self.stiffness=float(p.get('stiffness',0.))
                k=float(p.get('lateral_k',0.))
                if 'lateral_mask' in p and float(w@p['lateral_mask'])<.5:
                    k=0.
                if k:
                    jl=np.einsum('k,kij->ij',w,p['center_Jl'])[:3]
                    jr=np.einsum('k,kij->ij',w,p['center_Jr'])[:3]
                    axis=p['center_axis']/np.linalg.norm(p['center_axis'])
                    self.task=(jl,jr,np.eye(3)-np.outer(axis,axis),k,float(p.get('lateral_d',0.)))
        return goals

    def centre(self,w,q,limit=.002):
        """Linearised right-in-left wrist pose error, corrected through right arm goals.

        All matrices are fitted offline on training demonstrations. Only the
        measured left arm and this policy's own right-arm offset enter at run time
        (no object state, solver or clock). Using the commanded right offset rather
        than delayed right encoders avoids a loop around the servo lag."""
        p=self.weights
        active=float(w@p['center_mask'])
        if active<.5:
            self.offset*=.8
            return self.offset
        left,right=slice(17,24),slice(31,38)
        key=self.keys[:,1]
        error=(np.einsum('k,ki->i',w,self.center)
               +np.einsum('k,kij,kj->i',w,p['center_Jl'],q[left][None]-key[:,left])
               -w@p['center_T'])
        jac=np.einsum('k,kij->ij',w,p['center_Jr'])

        def solve(e):
            return -jac.T@np.linalg.solve(jac@jac.T+.05*np.eye(6),e)
        # Slow integral on the measured residual: compensates load deflection of
        # the right arm without a fast loop around the delayed encoders.
        actual=error+np.einsum('k,kij,kj->i',w,p['center_Jr'],q[right][None]-key[:,right])
        self.integral=np.clip(getattr(self,'integral',np.zeros(7))+self.gain*solve(actual),-.02,.02)
        goal=np.clip(solve(error)+self.integral,-.06,.06)
        self.offset[right]+=np.clip(goal-self.offset[right],-limit,limit)
        self.error=error
        return self.offset
