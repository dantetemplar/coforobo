"""Regression tests of the new PPO data and inference boundaries."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_fast import Fast,observe,interpolate
from experiments.bare.bare_ppo import Agent,batch,privileged,PRIVILEGED,reward,update
from experiments.bare.bare_residual import AXES,LIMIT,Motor,Residual,VERSION,blend,features,load_motor,readings
from experiments.common.proprio import Packet


def packet(pressure=1.):
    imu = np.zeros((2,10))
    imu[:,0] = 1.
    return Packet(np.zeros(45),np.zeros(45),np.zeros(45),imu,np.full((2,33),pressure))


class BarePPO(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5003)
        self.limits = np.tile([-1.,1.],(45,1))

    def test_zero_identity_and_sensor_causality(self):
        for cls,period in ((Residual,20),(Fast,5)):
            net = Motor()
            servo = cls(net,self.limits)
            for i in range(120):
                servo.append(packet(i/100.))
            commands = np.tile(np.linspace(-.2,.6,45),(period,1))
            actual,x,a = servo.adjust(commands,commands[0])
            np.testing.assert_array_equal(commands,actual)
            np.testing.assert_array_equal(a,0.)
            expected = np.stack([readings(packet(i/100.)) for i in range(20,120)])
            np.testing.assert_array_equal(servo.samples,expected)
            self.assertEqual(len(x),131)
            with torch.no_grad():
                net.net[-1].weight.fill_(.01)
                net.net[-1].bias.fill_(.1)
            before = x.copy()
            servo.append(packet(4.))
            changed,y,_ = servo.adjust(commands,commands[0])
            self.assertFalse(np.array_equal(before,y))
            self.assertEqual(set(np.flatnonzero((changed!=commands).any(0))),set(AXES))
            np.testing.assert_array_equal(before,x)

    def test_actor_never_reads_critic_state(self):
        agent = Agent()
        x = torch.randn(4,131)
        a = agent.actor(x).detach().clone()
        v = agent.value(x,torch.ones(4,PRIVILEGED))
        b = agent.value(x,torch.zeros(4,PRIVILEGED))
        self.assertFalse(torch.equal(v,b))
        v.sum().backward()
        self.assertTrue(all(p.grad is None for p in agent.actor.parameters()))
        torch.testing.assert_close(agent.actor(x),a,rtol=0.,atol=0.)
        with self.assertRaises(RuntimeError):
            agent.actor(torch.randn(4,131+PRIVILEGED))
        with self.assertRaises(AttributeError):
            privileged(None)

    def test_rates_and_bounds(self):
        for func,n in ((blend,20),(interpolate,5)):
            offset = np.zeros(3)
            previous = np.zeros(45)
            commands = np.zeros((n,45))
            for i in range(100):
                u = np.full(3,10. if i%20<10 else -10.)
                actual,offset = func(commands,offset,u,self.limits,previous)
                self.assertLessEqual(abs(np.diff(actual,axis=0,prepend=previous[None])).max(),.004)
                self.assertTrue((abs(actual[:,AXES])<=LIMIT).all())
                np.testing.assert_allclose(actual[-1,AXES],offset,atol=1.e-14)
                previous = actual[-1]
            for bad in (np.array([np.nan]*3),np.ones(4)):
                with self.assertRaises(ValueError):
                    func(commands,offset,bad,self.limits,previous)
            commands[-1,1] = .005
            with self.assertRaises(ValueError):
                func(commands,offset,u,self.limits,previous)
            with self.assertRaises(ValueError):
                func(np.ones((n,45))*2.,offset,u,self.limits,np.ones(45)*2.)

    def test_sensor_validation(self):
        signals = np.zeros((100,68))
        for func in (features,observe):
            with self.assertRaises(ValueError):
                func(signals[:-1],np.zeros(45),np.zeros(3))
            contaminated = signals.copy()
            contaminated[-1,20] = np.nan
            with self.assertRaises(ValueError):
                func(contaminated,np.zeros(45),np.zeros(3))

    def test_physical_objective(self):
        grip = np.tile([13.,8.,5.],(20,1))
        pads = np.full((20,2),1.5)
        v = np.zeros(20)
        good = reward(grip,pads,v,v,False)
        for other in (reward(grip,pads*0.,v,v,False),reward(grip,pads,v,v,True),
                      reward(grip*2.,pads,v,v,False),reward(grip,pads,v,v+3.,False),
                      reward(grip,pads*[2.,0.],v,v,False),reward(grip,pads*6.,v,v,False)):
            self.assertLess(other,good)

    def test_on_policy_update_and_rejection(self):
        agent = Agent()
        opt = torch.optim.Adam(agent.parameters(),lr=.0005)
        signals = np.ones((100,68))
        x = features(signals,np.zeros(45),np.zeros(3))
        truth = torch.ones(PRIVILEGED)
        samples = []
        with torch.no_grad():
            for _ in range(32):
                obs = torch.from_numpy(x)
                dist = agent.distribution(obs)
                a = dist.sample()
                samples.append((x,truth.numpy(),a.numpy(),dist.log_prob(a).sum().item(),
                                agent.value(obs,truth).item(),float(a[0])))
        data = batch(samples)
        self.assertAlmostEqual(data['returns'][-1],data['reward'][-1],places=6)
        stats = update(agent,opt,[data])
        self.assertEqual(stats['transitions'],32)
        self.assertGreater(float(agent.actor.net[-1].weight.detach().norm()),0.)
        with self.assertRaises(AssertionError):
            update(agent,opt,[dict(data,old_logp=data['old_logp']+10)])

    def test_export_rejects_critic_and_modified_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            bc,vision = folder/'base',folder/'vision'
            bc.write_bytes(b'field')
            vision.write_bytes(b'eye')
            state = dict(version=VERSION,motor=Motor().state_dict(),actor=digest(bc),visual=digest(vision),update=1)
            path = folder/'motor.pt'
            torch.save(state,path)
            self.assertIsInstance(load_motor(path,bc,vision),Motor)
            torch.save(dict(state,critic={}),folder/'bad.pt')
            with self.assertRaises(ValueError):
                load_motor(folder/'bad.pt',bc,vision)
            bc.write_bytes(b'other')
            with self.assertRaises(ValueError):
                load_motor(path,bc,vision)
