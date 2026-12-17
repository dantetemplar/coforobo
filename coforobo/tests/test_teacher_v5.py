"""CPU invariants for the batched reach pilot, independent of Modal credentials."""
import tempfile
import unittest
from pathlib import Path

import torch

from coforobo.expert.v5 import OBS, ActorCritic, observation, ticks
from coforobo.expert.v5_scene import COFFEE_DIM, SCENE_DIM, StationGeometry, coffee_state
from coforobo.expert.v5_train import advantages, finish_update, load, log_prob, save, update_policy


class TeacherV5Test(unittest.TestCase):
    def test_budget_boundary(self):
        self.assertFalse(finish_update(1,10,250.,300.,10.))
        self.assertTrue(finish_update(2,10,285.,300.,10.))
        self.assertFalse(finish_update(2,10,285.,None,10.))
        self.assertTrue(finish_update(10,10,285.,None,10.))

    def test_schedule(self):
        self.assertEqual([ticks(i) for i in range(3)],[33,34,33])
        self.assertEqual(sum(ticks(i) for i in range(1800)),60000)

    def test_features(self):
        q = torch.zeros(4,45)
        pose = torch.randn(4,2,7)
        def inputs():
            return observation(q,q,torch.zeros(4,66),q,pose,torch.zeros(4,SCENE_DIM),torch.zeros(4,COFFEE_DIM))
        x = inputs()
        pose[:,:,3:].neg_()
        self.assertEqual(x.shape,(4,OBS))
        torch.testing.assert_close(x,inputs())

    def test_station_and_material(self):
        import mujoco as mj
        import numpy as np

        from coforobo.env.bare import BareStation
        m,bed = BareStation.draw(4217).build(fixed=True)
        station = StationGeometry(m,'cpu')
        data = mj.MjData(m)
        data.qpos[station.travel] = .003
        mj.mj_forward(m,data)
        poses = torch.tensor(data.qpos[-14:],dtype=torch.float32).repeat(2,1)
        poses[1,0] += .02
        x = station.features(poses,torch.tensor([.003,.003]))
        self.assertEqual(x.shape,(2,SCENE_DIM))
        for i,k in ((0,'fork'),(3,'fork_b'),(9,'mat'),(12,'cap')):
            np.testing.assert_allclose(x[0,i:i+3],data.geom(k).xpos,atol=1e-6)
        np.testing.assert_allclose(x[0,6:9],data.site('dose_target').xpos,atol=1e-6)
        self.assertAlmostEqual(float(x[0,20]-x[1,20]),.02,places=6)
        self.assertFalse(coffee_state(bed).any())
        bed.fill = 1.
        bed.h.fill(bed.capacity/len(bed.h))
        bed.update_heights()
        bed.bound = True
        bed.depth[:] = .002
        c = coffee_state(bed)
        self.assertEqual(len(c),COFFEE_DIM)
        self.assertAlmostEqual(c[0],18.)
        self.assertTrue((c[8:15]>0).all())
        np.testing.assert_allclose(c[15:22],bed.h[0]*1000-2,atol=1e-5)

    def test_timeout_bootstrap(self):
        advantage = advantages(torch.zeros(2,1),torch.ones(2,1),torch.ones(1))
        self.assertAlmostEqual(advantage[-1].item(),-.001,places=6)
        self.assertAlmostEqual(advantage[0].item(),-.001*(1+.999*.95),places=6)

    def test_ppo_and_resume(self):
        net = ActorCritic()
        optimizer = torch.optim.AdamW(net.parameters(),lr=5e-5)
        x = torch.randn(4,8,OBS)
        with torch.no_grad():
            y,value = net(x)
            self.assertEqual(y.shape,(4,8,36))
            mu = y[:,:,:28]
            action = mu+torch.randn_like(mu)*net.log_std.exp()
            lp = log_prob(mu,net.log_std,action)
        update_policy(net,optimizer,(x,action,lp,value,torch.randn_like(value),value[-1]))
        self.assertFalse(torch.equal(y,net(x)[0]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = save(root,net,optimizer,'ppo',3,{},lambda:None)
            other = ActorCritic()
            opt = torch.optim.AdamW(other.parameters())
            self.assertEqual(load(root,ckpt,other,opt),3)
            torch.testing.assert_close(net(x)[0],other(x)[0])
            with self.assertRaises(ValueError):
                load(root,'../'+ckpt,other,opt)
