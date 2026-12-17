"""CPU invariants for the batched reach pilot, independent of Modal credentials."""
import tempfile
import unittest
from pathlib import Path

import torch

from coforobo.expert.v5 import OBS, ActorCritic, observation, ticks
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
            return observation(q,q,torch.zeros(4,66),q,pose)
        x = inputs()
        pose[:,:,3:].neg_()
        self.assertEqual(x.shape,(4,OBS))
        torch.testing.assert_close(x,inputs())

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
