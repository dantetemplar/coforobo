"""Teacher-only physical observations, never policy features of the visual student."""
from __future__ import annotations

import mujoco as mj
import numpy as np
import torch

from coforobo.env.bed import FLOOR, ZONE

SCENE_DIM = 32
COFFEE_DIM = 25


def coffee_state(bed):
    """Current masses (g), fractional peak compression and peak heights (mm)."""
    budget = bed.mass_budget()
    loose = bed.initial-FLOOR
    compression = np.divide(bed.depth,loose,out=np.zeros(7),where=loose>0)
    height = np.zeros(7)
    np.maximum.at(height,ZONE,bed.surface()-FLOOR)
    result = np.r_[1000*budget['basket'],1000*bed.mass,compression,1000*height,
                   1000*budget['spilled'],1000*budget['airborne'],1000*budget['dispensed']]
    if not np.isfinite(result).all() or not np.isclose(result[0],result[1:8].sum(),atol=1e-6):
        raise ValueError('Inconsistent coffee state')
    return result.astype('f')


class StationGeometry:
    """Cache static rigid transforms once. Only the button slides during a rollout."""
    def __init__(self,m,device):
        d = mj.MjData(m)
        mj.mj_kinematics(m,d)  # frame transforms only, no integration or contact solve
        def point(obj):
            b = int(obj.bodyid[0])
            return d.xpos[b]+d.xmat[b].reshape(3,3)@obj.pos
        j = m.joint('travel')
        self.travel = j.qposadr.item()
        base = np.stack([point(m.geom('fork')),point(m.geom('fork_b')),point(m.site('dose_target')),
                         point(m.geom('mat')),point(m.geom('cap'))])
        self.xyz = torch.tensor(base,dtype=torch.float32,device=device)
        self.axis = torch.tensor(d.xaxis[j.id],dtype=torch.float32,device=device)
        self.rotation = torch.tensor(d.xquat[m.body('grinder').id],dtype=torch.float32,device=device)
        self.zero = float(m.qpos0[self.travel])

    def features(self,objects,travel):
        """World XYZ in m, wxyz grinder orientation, travel in mm, relative XYZ in m."""
        n = len(objects)
        objects = objects.view(n,2,7)
        basket,tamper = objects[:,0,:3],objects[:,1,:3]
        slide = travel.reshape(n,1)-self.zero
        button = self.xyz[4]+slide*self.axis
        return torch.cat((self.xyz[:4].flatten().expand(n,-1),button,self.rotation.expand(n,-1),1000*slide,
                          self.xyz[0]-basket,self.xyz[1]-basket,self.xyz[2]-basket,tamper-basket),dim=1)
