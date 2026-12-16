"""Encoder-only bimanual impedance. No access to the plant or its free bodies."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from coforobo.control.arms import Arms


@dataclass(frozen=True)
class Gains:
    k: float=12.  # N/mm
    d: float=.15  # N per mm/s
    i: float=.01
    radius: float=7.
    start: float=21.
    cap: float=14.
    bx: float=0.
    by: float=0.
    lock: bool=False
    correction: float=0.
    rotation: float=0.
    mix: float=1.
    relief: float=0.
    rebound: float=0.
    alpha: float=.06
    squeeze: float=0.
    orient: float=0.
    angular_d: float=0.


def features(packet):
    return np.concatenate([packet.q[31:],packet.touch.ravel()])


def base_features(x,a):
    z=(x-a['zero'])/a['sigma']
    return np.concatenate([z,z[..., :14]**2],axis=-1).clip(-4.,4.)


def slip_input(x,initial,height,phase):
    # Positions, palm load and fingertip group forces, all from the hand bus.
    fingers=x[..., :14]
    skin=x[...,14:].reshape(*x.shape[:-1],2,33)
    pressure=skin[..., :21].reshape(*x.shape[:-1],6,7).sum(-1)
    palm=skin[...,1,21:].sum(-1)
    return np.concatenate([fingers,pressure,initial[..., :14],initial[...,14:][...,[5,6,11,18,33,34,42,49]],
                           np.stack([palm,height,phase,phase*palm,phase*height],axis=-1)],axis=-1)


def grip_frame(a,hand_key):
    """Independent, per-hand calibration from robot signals in free space."""
    points=[]
    for i in range(2):
        x=hand_key[a['input_idx'][i]]
        z=((x-a['input_mean'][i])/a['input_scale'][i]).clip(-4.,4.)
        distance=np.square(a['training_keys'][i]-z).sum(1)
        points.append(a['output_mean'][i]+np.exp(-distance/a['width'][i])@a['coef'][i])
    return points


def infer(a,inputs):
    z=((inputs-a['net_mean'])/a['net_scale']).clip(-4.,4.).astype('f')
    h=a['weight0']@z+a['bias0']
    for i in (1,2):
        h=h/(1.+np.exp(-h.clip(-40,40)))
        h=np.einsum('ijk,ik->ij',a[f'weight{i}'],h)+a[f'bias{i}']
    return h.mean(0)


class RelativeServo:
    """Regulate lateral alignment of calibrated grip frames, not their separation."""
    def __init__(self,calib,gains):
        self.robot=Arms()
        self.g=gains
        self.a=calib
        m=self.robot.model
        self.cols=m.jnt_dofadr[m.actuator_trnid[:,0]]
        self.j=np.empty((2,6,m.nv))
        self.integral=np.zeros(3)
        self.error=np.zeros(3)
        self.force=np.zeros(3)
        self.active=False
        self.effort=np.zeros(7)
        self.engaged=False
        self.height=0.
        self.phase=0.
        self.palm=0.
        self.squeeze=0.
        self.rebound=0.
        self.bias=np.zeros(2)
        self.frozen=None
        self.reference_bias=np.zeros(2)
        self.history=deque(maxlen=1000)

    def estimate(self,packet):
        a=self.a
        x=features(packet)
        return a['mean']+((x-a['x0'])/a['std']).clip(-4.,4.)@a['weights']

    def torque(self,packet):
        g=self.g
        robot=self.robot
        m,d=robot.model,robot.data
        xyz,rot=robot.forward(packet.q)
        rel=self.estimate(packet) if self.frozen is None else self.frozen
        if self.frozen is None and 'averages' in self.a:
            self.history.append(features(packet))
        left=xyz[0]+rot[0]@rel[:3]
        right=xyz[1]+rot[1]@rel[6:9]
        normal=rot[0]@rel[3:6]
        normal/=np.linalg.norm(normal)
        delta=right-left
        height=float(delta@normal)
        error=delta-height*normal
        self.height=height
        self.error=error
        self.active=abs(height)<g.start and error@error<g.radius**2
        if not self.active:
            self.integral*=.98
            self.squeeze*=.998
            self.force.fill(0.)
            self.effort.fill(0.)
            return self.effort
        self.engaged=True
        if g.lock and self.frozen is None and height<9.:
            self.frozen=rel.copy()
            self.initial=features(packet)
            if 'net_mean' in self.a:
                self.hand_key=np.concatenate([self.initial,packet.q[:31]])
                if 'training_keys' in self.a:
                    signal=self.hand_key
                    if 'averages' in self.a:
                        if len(self.history)!=1000:
                            raise ValueError('Insufficient causal hand history')
                        avg=np.stack(self.history).reshape(5,200,80).mean(1)
                        signal=np.r_[signal,avg.ravel()]
                    lgrip,rgrip=grip_frame(self.a,signal)
                    change=rot[1]@(rgrip-rel[6:9])-rot[0]@(lgrip-rel[:3])
                    self.reference_bias=change[:2]
            if 'base' in self.a:
                x0=np.r_[self.initial,packet.q[:31]]
                self.zero_error=self.a['intercept']+base_features(x0,self.a)@self.a['base']
        # All Jacobians are evaluated on a robot-only FK clone driven by encoders.
        mj.mj_comPos(m,d)
        for jac,body in zip(self.j,robot.links,strict=True):
            mj.mj_jac(m,d,jac[:3],jac[3:],right*.001,body)
        dq=packet.dq[robot.order]
        speed=(self.j[1]-self.j[0])[:,self.cols]@dq
        v=speed[:3]*1000
        v-=normal*(normal@v)
        alpha=min(1.,(g.start-abs(height))*.25)
        e=error-np.array([g.bx,g.by,0.])
        load=packet.touch[1,21:].sum()
        if load>38.:
            self.phase=1.
        self.palm+=.045*(load-self.palm)
        if g.squeeze:
            request=g.squeeze*np.clip((self.palm-3.)/20.,0.,1.)
            self.squeeze+=.005*(request-self.squeeze)
        if g.rebound:
            # Static friction leaves a lateral bias as the palm unloads. Use
            # measured hand load and hysteresis rather than a timed offset.
            release=self.phase*np.clip((55.-self.palm)/24.,0.,1.)
            target=.45*np.clip(self.palm/48.,0.,1.)+.82*release
            self.rebound+=.018*(target-self.rebound)
            e[:2]-=g.rebound*self.rebound*np.array([.38,1.])
        if g.correction and self.frozen is not None:
            a=self.a
            feat=slip_input(features(packet),self.initial,height,self.phase)
            pred=a['bias']+((feat-a['mx'])/a['sx']).clip(-4.,4.)@a['slip']
            if 'base' in a:
                pred+=self.zero_error
            if 'net_mean' in a:
                estimate=infer(a,np.concatenate([feat,self.hand_key,packet.touch.ravel()]))
                pred=pred*(1.-g.mix)+g.mix*(estimate+self.reference_bias)
            self.bias+=g.alpha*(np.clip(pred,-1.2,1.2)-self.bias)
            e[:2]+=g.correction*self.bias
        self.integral=np.clip(self.integral-g.i*e,-g.cap*.5,g.cap*.5)
        force=-g.k*e-g.d*v+self.integral
        force-=normal*(normal@force)
        self.force=force*(alpha*min(1.,g.cap/(np.linalg.norm(force)+1.e-9)))
        jac=self.j[1][:,self.cols[31:38]]
        self.effort=jac[:3].T@self.force
        if g.relief:
            self.effort+=jac[:3].T@normal*(g.relief*np.clip((packet.touch[1,21:].sum()-33.)/18.,0.,1.))
        if g.rotation:
            axis=rot[1]@rel[9:12]
            if g.orient:
                axis=axis+rot[1][:,0]*(g.orient*np.clip((self.palm-8.)/38.,0.,1.))
            omega=speed[3:]
            moment=g.rotation*np.cross(axis,normal)-g.angular_d*(omega-normal*(omega@normal))
            self.effort+=alpha*jac[3:].T@moment.clip(-2.,2.)
        return self.effort
