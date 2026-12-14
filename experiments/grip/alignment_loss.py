"""Offline loss on the consequences of angular errors near a nominal palm grip.

The spatial metric is a training signal from a bare robot. It is not exported,
used for phase selection, or applied as an IK correction at inference.
"""
import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F

from experiments.common.policy import OUT


def jacobians(inputs,labels):
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    d = mj.MjData(m)
    hand = m.body('right_hand_mount').id
    jac = np.empty((6,m.nv))
    maps = np.empty((len(inputs),6,7),dtype='f')
    for i,(obs,y) in enumerate(zip(inputs,labels,strict=True)):
        d.qpos[21] = obs[0]
        d.qpos[38:45] = obs[8:15]+.001*y[:7]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        point = d.xpos[hand]+d.xmat[hand].reshape(3,3) @ [.118,.099,0.]
        mj.mj_jac(m,d,jac[:3],jac[3:],point,hand)
        maps[i] = jac[:,37:44]
    return torch.from_numpy(maps)


def loss(predicted,expected,linear):
    # mrad times metres/radian gives mm; tilt is milliradians. Penalize
    # translations laterally more than vertically. Keep the angular BC loss
    # as a separate objective to retain redundancy and pressure supervision.
    delta = (linear @ (predicted[:,:7]-expected[:,:7]).unsqueeze(-1)).squeeze(-1)
    xy = delta[:,:2]
    distance = torch.linalg.vector_norm(xy,dim=1)
    planar = F.smooth_l1_loss(xy,torch.zeros_like(xy),beta=.08)
    vertical = F.smooth_l1_loss(delta[:,2],torch.zeros_like(delta[:,2]),beta=.18)
    rotation = F.smooth_l1_loss(delta[:,3:5],torch.zeros_like(xy),beta=.8)
    return planar+.5*F.relu(distance-.18).mean()+.20*vertical+.045*rotation
