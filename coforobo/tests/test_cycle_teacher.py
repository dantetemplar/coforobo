"""Checks for free-base curriculum actions and physical observables."""
import os
import unittest

import numpy as np
import torch

from coforobo.env.bare import BareStation
from coforobo.expert.cycle_contacts import channels
from coforobo.expert.cycle_env import INPUT, Cycle, standing
from coforobo.expert.cycle_train import Policy


class CycleTeacher(unittest.TestCase):
    def test_channels(self):
        m,_ = BareStation.draw(17980019).build()
        lookup = channels(m)
        np.testing.assert_array_equal(lookup,lookup.T)
        for a,b,col in (('basket_base','fork',3),('basket_base','fork_b',4),('cap','finger_pad',5),
                        ('tamper_base','bed_3',16),('rim_6','tamper_base',20),('palm_band_5','wood_7',12),
                        ('shell_left_hand_index_1_link_3','sleeve_11',2)):
            self.assertEqual(lookup[m.geom(a).id,m.geom(b).id],col)

    def test_stance_commands(self):
        q = torch.zeros(9,67)
        q[:,2:4] = torch.tensor([1.04252,1.])
        targets = standing(q,torch.zeros(9,64),torch.cat((torch.zeros(1,8),torch.eye(8))),torch.zeros(17))
        self.assertTrue((targets[1:].abs().amax(1)>0).all())
        self.assertFalse(targets[0].any())
        self.assertTrue(torch.isfinite(targets).all())
        self.assertEqual(Policy()(torch.zeros(9,INPUT))[0].shape,(9,36))

    @unittest.skipUnless(os.environ.get('COFOROBO_CCD_PACKED')=='1','explicit packed GPU test')
    def test_material(self):
        import warp as wp
        wp.init()
        stream = torch.cuda.Stream()
        with torch.no_grad(),torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
            env = Cycle(8,17980019)
            b = env.bed
            pose = torch.zeros(8,7,device='cuda')
            pose[:,:3] = env.chute
            pose[:,3] = 1.
            pose[4:,0] += .09
            zero = torch.zeros_like(pose)
            b.reset(dict(h=torch.zeros_like(b.h),depth=zero,lost=zero[:,0],last=pose[:,:3],
                         vel=zero[:,:3],omega=zero[:,:3],rotation=torch.eye(3,device='cuda'),status=zero))
            live = torch.ones(8,device='cuda',dtype=torch.bool)
            for i in range(365):
                b.advance(pose,env.chute,torch.full((8,),min(3500,10*(i+1)),device='cuda'),live)
            env.check()
            state = b.features()
            self.assertTrue((state[:4,0]>17.9).all())
            self.assertTrue((state[4:,22]>17.9).all())
            self.assertTrue((state[4:,0]==0).all())
            self.assertTrue(torch.allclose(state[:,0]+state[:,22]+state[:,23],state[:,24]))
            load = torch.zeros_like(zero)
            load[:4] = 8.
            b.compress(load,torch.full_like(load,.0001))
            self.assertTrue((b.depth[:4]>0).all())
            self.assertFalse(b.depth[4:].any())
