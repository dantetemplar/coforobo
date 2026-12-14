"""A learned relative-arm reflex. Inputs: encoder FK in an empty robot and hand packets.

No object points, scene, IK or target pose in the inference graph. The additional
readout returns seven angular corrections; frame features use robot links only.
"""
import mujoco as mj
import numpy as np
import torch

from experiments.common.compress_net import Hand, NOMINAL
from experiments.common.policy import OUT
from experiments.common.proprio import actuator_map


class Arms:
    def __init__(self):
        self.model = m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
        if m.nq!=52 or m.nu!=45:
            raise ValueError('Expected bare H2')
        self.data = mj.MjData(m)
        self.address = m.jnt_qposadr[m.actuator_trnid[:,0]]
        self.order = actuator_map(m)
        self.links = [m.body(side+'_hand_mount').id for side in ('left','right')]

    def forward(self,q):
        d = self.data
        d.qpos[self.address] = q[self.order]
        mj.mj_kinematics(self.model,d)
        return d.xpos[self.links]*1000,d.xmat[self.links].reshape(2,3,3)


def relative(points,rotations):
    left = rotations[...,0,:,:].swapaxes(-2,-1)
    displacement = (left @ (points[...,1,:]-points[...,0,:])[...,None])[...,0]
    attitude = left @ rotations[...,1,:,:]
    return np.concatenate([displacement,100*attitude.reshape(*displacement.shape[:-1],9)],axis=-1)


def sensations(packet):
    return np.concatenate((packet.q[31:],packet.tau[31:],packet.touch.ravel()))


class Coupling(torch.nn.Module):
    """Linear wrist geometry plus a nonlinear, hand-load-dependent adjustment."""
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.direct = nn.Linear(294,7)
        self.adjust = nn.Sequential(nn.Linear(282,128),nn.SiLU(),nn.Linear(128,96),
                                    nn.SiLU(),nn.Linear(96,7))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self,z):
        return self.direct(z)+self.adjust(z[...,12:])


class PairFeedback:
    def __init__(self,path):
        from coforobo.perception.dino_encoder import digest
        from pathlib import Path
        model = torch.load(path,weights_only=True,map_location='cpu')
        base = Path(model['base'])
        if digest(base)!=model['sha256']:
            raise ValueError('Different baseline feedback')
        self.hand = Hand(base)
        self.arms = Arms()
        self.mean,self.scale = [model[k].numpy() for k in ('mean','scale')]
        self.coupling = None
        if 'coupling' in model:
            self.coupling = Coupling().eval()
            self.coupling.load_state_dict(model['coupling'])
        else:
            self.weights = model['weights'].numpy()
        self.fast = self.slow = None
        self.delta = np.zeros(7)
        self.velocity = np.zeros(7)
        self.gain = float(model['gain'])

    @property
    def samples(self):
        return self.hand.samples

    @samples.setter
    def samples(self,value):
        self.hand.samples = value

    @torch.no_grad()
    def correct(self,nominal,packet):
        result = self.hand.correct(nominal,packet)
        sample = sensations(packet)
        if self.fast is None:
            self.fast,self.slow = sample.copy(),sample.copy()
        self.fast += .04*(sample-self.fast)
        self.slow += .005*(sample-self.slow)
        if self.hand.samples%5==1:
            geometry = relative(*self.arms.forward(packet.q))
            x = np.concatenate([geometry,sample,self.fast,self.slow])
            z = ((x-self.mean)/self.scale).clip(-6.,6.)
            if self.coupling is not None:
                update = self.coupling(torch.tensor(z,dtype=torch.float32)).numpy()
            else:
                update = np.append(z,1.) @ self.weights
            context = self.hand.model
            base = torch.tensor(nominal[NOMINAL],dtype=torch.float32)
            activation = context.pose(((base-context.mean[:22])/context.scale[:22]).clamp(-5,5)).sigmoid().item()
            self.velocity = activation*self.gain*update.clip(-15.,15.)-(.002+.025*(1.-activation))*self.delta
        self.delta = np.clip(self.delta+self.velocity.clip(-.10,.10),-20.,20.)
        result[31:38] += .001*self.delta
        return result
