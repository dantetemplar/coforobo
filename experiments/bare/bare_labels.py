"""Offline retargeting labels for a tilted grasp, including the open-fork approach.

The controller never imports this module. Solve new left-arm angles using the
original synthetic training targets. Grasp alignment approximates the deflection
of a real grip; no object is attached to the wrist in any physics experiment.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pair_feedback import Arms


class Chain:
    """Batched geometric Jacobian for a seven-axis arm, fixed torso."""
    def __init__(self,m,side='left',margin=0.):
        data = mj.MjData(m)
        mj.mj_kinematics(m,data)
        ids = {'left':slice(17,24),'right':slice(31,38)}[side]
        joints = m.actuator_trnid[ids,0]
        links = np.r_[m.jnt_bodyid[joints],m.body(side+'_hand_mount').id]
        np.testing.assert_array_equal(m.body_parentid[links[1:]],links[:-1])
        np.testing.assert_array_equal(m.jnt_pos[joints],0.)
        root = m.body_parentid[links[0]]
        self.start = data.xpos[root].copy(),data.xmat[root].reshape(3,3).copy()
        self.xyz = m.body_pos[links]
        self.basis = Rotation.from_quat(m.body_quat[links][:,[1,2,3,0]]).as_matrix()
        self.axes = m.jnt_axis[joints]
        if not 0.<=margin<.02:
            raise ValueError('Invalid training margin')
        self.lo,self.hi = m.actuator_ctrlrange[ids].T.copy()
        self.lo += margin
        self.hi -= margin

    def fk(self,q):
        p,r = self.start
        rotations = Rotation.from_rotvec((q[:,:,None]*self.axes).reshape(-1,3)).as_matrix().reshape(len(q),7,3,3)
        pivots,axes = [],[]
        for i in range(7):
            p = p+r @ self.xyz[i]
            r = r @ self.basis[i]
            pivots.append(np.broadcast_to(p,(len(q),3)))
            axes.append(np.broadcast_to(r @ self.axes[i],(len(q),3)))
            r = r @ rotations[:,i]
        p = p+r @ self.xyz[7]
        r = r @ self.basis[7]
        axes = np.stack(axes,axis=1)
        linear = np.cross(axes,p[:,None]-np.stack(pivots,axis=1))
        return p,r,np.concatenate([linear,.12*axes],axis=2)

    def solve(self,q,xyz,orientation):
        val = q.copy()
        for _ in range(14):
            p,r,jt = self.fk(val)
            omega = Rotation.from_matrix(orientation @ r.transpose(0,2,1)).as_rotvec()
            err = np.column_stack((xyz-p,.12*omega))
            if abs(err).max()<2.e-8:
                break
            # Redistribute toward the null space as any axis reaches its limit.
            delta = np.zeros_like(q)
            full = jt.copy()
            for _ in range(4):
                residual = err-np.einsum('nji,nj->ni',full,delta)
                normal = jt.transpose(0,2,1) @ jt+np.eye(6)*1.e-6
                step = (jt @ np.linalg.solve(normal,residual[:,:,None]))[:,:,0]
                trial = val+delta+step
                clipped = (trial<self.lo)|(trial>self.hi)
                delta = trial.clip(self.lo,self.hi)-val
                if not clipped.any():
                    break
                jt[clipped] = 0.
            val += delta.clip(-.14,.14)
        p,r,_ = self.fk(val)
        return val,np.linalg.norm(p-xyz,axis=1)*1000,Rotation.from_matrix(orientation @ r.transpose(0,2,1)).magnitude()*180/np.pi


def smooth(x):
    z = x.clip(0.,1.)
    return z*z*(3.-2.*z)


def adjust(chain,angles,ticks,incline,yaw,raise_mm):
    p,r,_ = chain.fk(angles)
    neutral = Rotation.from_euler('XY',[107,-90],degrees=True).as_matrix()
    v = np.array([-.120,0.,.008])-neutral @ [.094,-.074,0.]
    frame = r @ neutral.T
    center = p-frame @ v
    progress = smooth((ticks-4550.)/1190.)
    level = Rotation.from_euler('y',incline*progress[:,None],degrees=True).as_matrix()
    # Retarget the carrying orientation as well, to leave wrist pitch margin
    # at the grinder. All annotations here belong only to offline supervision.
    pivot = yaw*progress*smooth((center[:,1]-.080)/.110)
    turn = Rotation.from_euler('z',pivot[:,None],degrees=True).as_matrix()
    corrected = turn @ frame @ level
    displacement = np.broadcast_to(v,center.shape).copy()
    displacement[:,2] -= .001*raise_mm*progress
    point = center+np.einsum('nij,nj->ni',corrected,displacement)
    return chain.solve(angles,point,corrected @ neutral)


def relabel(chain,goals,incline=9.18,yaw=14.,raise_mm=4.05):
    # Solve every 40 ms, fit only a smooth change to the original 10 ms knots.
    k = np.unique(np.r_[450:2820:4,2819])
    original = goals[:,k,17:24].astype(float)
    result,linear,angular = adjust(chain,original.reshape(-1,7),np.tile(10*k,len(goals)),incline,yaw,raise_mm)
    change = result.reshape(original.shape)-original
    delta = CubicSpline(k,change,axis=1)(np.arange(450,2820))
    left = goals[:,:,17:24].astype(float)
    left[:,450:] += delta
    return left,linear,angular


def clearance(chain,goals,side,down):
    # Supervision only. Slide parallel to the visible cap face, keeping its
    # normal component and the button's travel and load constraints unchanged.
    if np.hypot(side,down)>=14.:
        raise ValueError('Offset outside physical button face')
    right = goals[:,:,31:38].astype(float)
    t = np.arange(1330,1801,2)
    q = right[:,t].reshape(-1,7)
    pos,rot,_ = chain.fk(q)
    travel = np.array([.919970561,.391987457,0.])
    tangent = np.array([travel[1]*side,-travel[0]*side,-down])*.001
    weight = smooth((t-1330)/116)*smooth((1800-t)/116)
    pos += np.tile(weight,len(goals))[:,None]*tangent
    moved,err,angle = chain.solve(q,pos,rot)
    change = (moved-q).reshape(len(goals),len(t),7)
    right[:,1330:1801] += CubicSpline(t,change,axis=1)(np.arange(1330,1801))
    return right,err,angle


def collect(root,dest,index,incline,yaw,raise_mm,side=0.,down=0.,margin=0.):
    dest.mkdir(exist_ok=False,parents=True)
    model = Arms().model
    chain = Chain(model,margin=margin)
    path = root/f'shard{index}/examples.npz'
    with np.load(path) as data:
        seeds,goals = data['seeds'],data['goals']
    if max(seeds)>=10**9:
        raise ValueError('Reserved labels')
    values = [relabel(chain,part,incline,yaw,raise_mm) for part in np.array_split(goals,len(goals)//8)]
    left,mm,deg = [np.concatenate(v) for v in zip(*values,strict=True)]
    arrays = dict(left=left.astype('f'),seeds=seeds)
    if side or down:
        other = Chain(model,'right')
        right,err,angle = clearance(other,goals,side,down)
        arrays['right'] = right.astype('f')
        mm = np.concatenate((mm,err))
        deg = np.concatenate((deg,angle))
        if (abs(np.diff(right,axis=1)).max()>.04 or np.maximum(right-other.hi,other.lo-right).max()>0.):
            raise ValueError('Invalid right wrist labels')
    lo,hi = model.actuator_ctrlrange[17:24].T
    report = dict(physical_trials=0,source=digest(path),index=index,incline=incline,yaw=yaw,raise_mm=raise_mm,
                  side=side,down=down,margin=margin,
                  samples=len(seeds),mm=np.percentile(mm,[50,99,100]).tolist(),deg=np.percentile(deg,[50,99,100]).tolist(),
                  slew_mrad_per_ms=float(abs(np.diff(left,axis=1)).max()*100),
                  limit_error=float(np.maximum(left-hi,lo-left).max()))
    print(report,flush=True)
    with (dest/'labels.npz').open('xb') as f:
        np.savez_compressed(f,**arrays)
    save(dest/'fit.json',report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('index',type=int,choices=range(5))
    p.add_argument('--incline',type=float,default=9.18)
    p.add_argument('--yaw',type=float,default=14.)
    p.add_argument('--raise-mm',type=float,default=4.05)
    p.add_argument('--side',type=float,default=0.)
    p.add_argument('--down',type=float,default=0.)
    p.add_argument('--margin',type=float,default=0.)
    collect(**vars(p.parse_args()))
