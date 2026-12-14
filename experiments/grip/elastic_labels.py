"""Offline first-order off-axis action labels. No runtime kinematics or pose signals.

Input rows contain the nominal joint commands and the two bandwidths of
measured telemetry. Simulate an infinitesimal coherent change of arm angles
at fixed finger state, and teach an opposing *angular* correction. This is a
local derivative prior, not an observed successful physical perturbation.
"""
import mujoco as mj
import numpy as np
import torch

from experiments.common.policy import OUT


def matrices(observations):
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    d = mj.MjData(m)
    jac = np.empty((6,m.nv))
    left = m.body('left_hand_mount').id
    right = m.body('right_hand_mount').id

    def linear(link,arm,offset):
        point = d.xpos[link]+d.xmat[link].reshape(3,3) @ offset
        mj.mj_jac(m,d,jac[:3],jac[3:],point,link)
        return jac[:,arm:arm+7].copy()

    def fk(pitch,angles):
        d.qpos[21] = pitch
        d.qpos[24:31] = angles[:7]
        d.qpos[38:45] = angles[7:]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)

    result = []
    # Approximate lever arms calibrated from offline teacher grasps, in the
    # corresponding local robot frames. They are never used by the actor.
    for x in observations:
        fk(x[0],x[22:36])
        a = linear(left,23,[.099,-.084,-.120])
        b = linear(right,37,[.119,.099,0.])
        fk(x[0],x[1:15])
        command = linear(right,37,[.119,.099,0.])
        # Only relative XY and leveling errors are penalised. Leave vertical
        # loading entirely under demonstrated pressure supervision.
        axes = [0,1,3,4]
        inv = np.linalg.pinv(command)
        perturb = np.stack([np.linalg.pinv(v)[:,axes] for v in (a,b)])
        result.append(np.concatenate([*perturb,inv[:,axes]],axis=0))
    return torch.as_tensor(np.stack(result),dtype=torch.float32)


def augment(batch,targets,transforms,gain):
    if batch.shape[1] not in (148,280):
        raise ValueError('Different tactile layout')
    size = len(batch)
    obs = batch.clone()
    y = targets.clone()
    # Train half of each batch without the synthetic perturbation. Units of
    # xyz and rotation: millimetres and milliradians respectively.
    d = torch.randn(size,2,4,device=batch.device)*batch.new_tensor([.45,.45,2.,2.])
    d[size//2:] = 0.
    shifts = torch.cat([d,(d[:,0]-d[:,1])[:,None]],axis=1)
    updates = (transforms.reshape(size,3,7,4) @ shifts.unsqueeze(-1)).squeeze(-1)
    angular = updates[:,:2].reshape(size,14)*.001
    width = (batch.shape[1]-22)//2
    for pos in (22,22+width):
        obs[:,pos:pos+14] += angular
    y[:,:7] += gain*updates[:,2]
    return obs,y.clamp(-40.,40.)
