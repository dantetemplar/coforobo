"""Short CPU regression checks; no volume, model download or CUDA required."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from coforobo.env.press_cell import Grounds
from coforobo.expert.ppo import PPOConfig, validate_windows
from coforobo.expert.worker import WindowEnv
from coforobo.policy.visual_student import JOINTS, MEMORY, Student
from coforobo.tests.test_expert import _write_synthetic_reference
from experiments.student.fit import history_indices, loss
from experiments.student.physical import RecoveryCell, RecoveryEnv, StudentCell, history, interpolate, window
from experiments.student.ppo_fit import schedule
from experiments.student.ppo_report import paired
from experiments.student.split import representatives


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_seed_partition(self):
        parts = json.loads(Path(__file__).with_name('split01.json').read_text())
        seen = set()
        for part, count in zip(('train','val','test'),(43,9,9),strict=True):
            episodes = parts[part]
            seeds = {row['seed'] for row in episodes.values()}
            self.assertEqual(len(seeds),count)
            self.assertEqual(len(list(representatives(episodes))),count)
            self.assertTrue(seeds.isdisjoint(seen))
            seen |= seeds
        self.assertEqual(sum(map(len,parts.values())),118)

    def test_ppo_curriculum(self):
        parts = json.loads(Path(__file__).with_name('split01.json').read_text())
        train = parts['train']
        prefixes = {n:Path(n) for n in list(representatives(train))[:8]}
        ppo = PPOConfig(total_iterations=40,num_envs=10,rollout_steps=96,seed=19)
        plan = schedule(train,Path('.'),prefixes,ppo)
        paths = [Path('refs')/(n+'.npz') for n in train]
        validate_windows(paths,ppo,plan)
        handoffs = [(w['prefix'],w['index']) for row in plan for w in row if w['phase']=='student']
        self.assertEqual(len(handoffs),27)  # one repeated reference fills the 80th slot
        self.assertEqual(len(set(handoffs)),24)
        self.assertEqual(plan,schedule(train,Path('.'),prefixes,ppo))
        with self.assertRaises(ValueError):
            validate_windows(paths[:-1],ppo,plan)
        with self.assertRaises(ValueError):
            schedule(train,Path('.'),{next(iter(parts['val'])):Path('bad')},ppo)

    def test_paired_ppo_comparison(self):
        old = {'a':True,'b':False}
        comparison = paired({'old':old,'new':{'b':True,'a':False}})
        self.assertEqual(comparison['changes']['old'],dict(gained=['b'],lost=['a']))
        with self.assertRaises(ValueError):
            paired({'old':old,'new':{'a':True}})

    def test_history_never_wraps(self):
        first = torch.tensor([0]*13+[13]*11)
        offsets = history_indices(first)
        for i,start in enumerate(first.tolist()):
            indices = torch.arange(start,len(first))
            v,s = window(indices,indices,i-start)
            self.assertEqual(len(v),MEMORY)
            self.assertTrue(torch.equal(v,offsets[i]))
            self.assertTrue(torch.equal(s,v))
            self.assertTrue(bool((v <= i).all()))

    def test_mask_and_motor_bounds(self):
        target = torch.zeros(1,15,29)
        pred = target.clone()
        pred[:,5:] = 1.
        valid = torch.arange(15)[None] < 5
        self.assertEqual(float(loss(pred,target,valid,torch.ones_like(pred))),0.)
        initial = np.zeros(45)
        goals = interpolate(initial,np.ones((15,29)),np.tile([-.03,.03],(45,1)).T)
        self.assertEqual(len(goals),100)
        self.assertLessEqual(np.abs(np.diff([initial,*goals],axis=0)).max(),.004)
        np.testing.assert_array_equal(goals[-1][JOINTS],.03)
        np.testing.assert_array_equal(goals[-1][:14],0.)
        with self.assertRaises(ValueError):
            interpolate(initial,np.full((15,29),np.nan),None)

    def test_dagger_exact_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'reference.npz'
            _write_synthetic_reference(path,ticks=160)
            env=RecoveryEnv(path)
            actor=StudentCell(env.domain,env.model,Grounds(env.domain.batch),env.initial)
            q=env.initial.copy()
            for i in range(32):
                q[actor.pos[17]] += .00005
                self.assertIsNone(actor.step(q))
            x=history(actor,np.random.default_rng(42))
            self.assertEqual(tuple(x.shape),(2255,))
            np.testing.assert_array_equal(x[-45:].numpy(),actor.prev.astype('f'))
            trace=Path(tmp)/'bc.npz'
            np.savez(trace,ticks=[32],commands=actor.commands,ctrl=actor.trace['ctrl'],
                     q=actor.data.qpos[None],dq=actor.data.qvel[None])
            worker=WindowEnv(path)
            status=worker.window(phase='student',prefix=str(trace),index=0,horizon_steps=1)
            self.assertTrue(status['verified'])
            self.assertEqual(worker.tick,32)
            self.assertTrue(worker.step(np.zeros(29))[3])
            self.assertEqual(worker.tick,52)
            env.reset()
            cell=env.cell
            assert isinstance(cell,RecoveryCell)
            cell.recorded=np.asarray(actor.trace['ctrl'])
            for cmd in actor.commands:
                q[cell.pos]=cmd
                self.assertIsNone(cell.step(q))
            np.testing.assert_array_equal(cell.data.qpos,actor.data.qpos)
            np.testing.assert_array_equal(cell.data.qvel,actor.data.qvel)
            env.tick=len(actor.commands)
            cell.recorded=None
            cell.targets=[]
            cell.inverse_target=cell.prev.copy()
            env.step(np.zeros(29))
            np.testing.assert_array_equal(worker.data.qpos,env.data.qpos)
            # Even a tiny state mismatch must reject the entire handoff.
            np.savez(trace,ticks=[32],commands=actor.commands,ctrl=actor.trace['ctrl'],
                     q=actor.data.qpos[None]+1.e-12,dq=actor.data.qvel[None])
            with self.assertRaises(AssertionError):
                worker.window(phase='student',prefix=str(trace),index=0,horizon_steps=1)
            self.assertEqual(len(cell.targets),20)
            self.assertLess(float(np.max(abs(np.diff(cell.targets,axis=0)))),.004)

    def test_fusion_and_temporal_gradients(self):
        torch.manual_seed(7)
        model=Student().eval()
        frames = torch.randn(1,MEMORY,20,817,requires_grad=True)
        sensors = torch.randn(1,MEMORY,2255,requires_grad=True)
        y = model(frames,sensors)
        self.assertEqual(tuple(y.shape),(1,15,29))
        y.square().mean().backward()
        assert frames.grad is not None and sensors.grad is not None
        self.assertGreater(float(frames.grad[0,0,:,:384].abs().sum()),0.)
        self.assertGreater(float(frames.grad[0,-1,:,384:768].abs().sum()),0.)
        self.assertGreater(float(sensors.grad.abs().sum()),0.)
