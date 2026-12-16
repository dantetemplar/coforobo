"""CPU checks for the task-space residual and the training split."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.contact import ContactEnv, smooth, support_cost
from coforobo.expert.env import EnvConfig
from coforobo.expert.ppo import PPOConfig, validate_windows
from coforobo.tests.test_expert import _write_synthetic_reference
from experiments.student.aligned import command_stream, encode_drive
from experiments.student.aligned_data import example
from experiments.student.contact_fit import schedule


class ContactTests(unittest.TestCase):
    def test_support_uses_short_dips(self):
        base = np.full(500,2.)
        grip = np.full((500,3),3.)
        handle = np.zeros(500)
        self.assertEqual(support_cost(base,grip,handle),0.)
        base[301] = .5
        self.assertGreater(support_cost(base,grip,handle),1.)
        base[301] = 2.
        grip[301,2] = .5
        self.assertGreaterEqual(support_cost(base,grip,handle),1.)
        grip[301,2] = 3.
        handle[419] = .01
        self.assertGreaterEqual(support_cost(base,grip,handle),1.)
        self.assertEqual([smooth(x) for x in (-1,0,.5,1,2)],[0.,0.,.5,1.,1.])

    def test_compensation_and_causality(self):
        prev=np.zeros(45)
        goal,trim,applied=encode_drive(np.ones(45),prev,np.full(45,40.),np.full(45,2.),
                                       np.zeros(45),.001,(-np.ones(45),np.ones(45)))
        self.assertLess(float(abs(goal).max()),.004)
        self.assertGreater(float(trim.max()),.5)
        np.testing.assert_allclose(applied,1.,atol=1.e-7)
        data=dict(desired=torch.zeros(500,45),trim=torch.zeros(500,45),ticks=torch.tensor([21,121,221]),
                  sensors=torch.zeros(3,2255),vision=torch.zeros(3,20,817))
        data['vision'][2]=10.
        data['desired'][121]=.001
        x,y=example(data,1)
        self.assertEqual(set(x),{'vision','sensors'})
        self.assertEqual(float(x['vision'].max()),0.)
        self.assertAlmostEqual(float(y['delta'][0,0]),.001)
        self.assertEqual(int(example(data,2)[1]['valid'].sum()),279)
        with self.assertRaises(ValueError):
            example(dict(data,render_q=torch.ones(3,60)),1)

    def test_delayed_knots(self):
        goals=np.full((131,45),.12)
        trims=np.zeros_like(goals)
        trims[:30]=1.
        stream=list(command_stream(goals,trims,np.zeros(45),30,20))
        y=np.array([p for p,t in stream])
        self.assertEqual(len(y),len(goals))
        self.assertFalse(y[:30].any())
        self.assertTrue(all(not t.any() for p,t in stream))
        self.assertLess(float(abs(np.diff(y,axis=0)).max()),.004)
        np.testing.assert_array_equal(y[-1],goals[-1])

    def test_schedule(self):
        group=json.loads(Path(__file__).with_name('split01.json').read_text())['train']
        cfg=PPOConfig(total_iterations=40,num_envs=10,rollout_steps=82)
        forks={k:Path(k) for k in sorted(group)[:8]}
        plan=schedule(sorted(group),forks,Path('.'),cfg)
        validate_windows([Path('refs')/(k+'.npz') for k in group],cfg,plan)
        self.assertEqual(sum(p['phase']=='student' for batch in plan for p in batch),24)
        self.assertEqual(sum('pushes' in p for batch in plan for p in batch),160)
        self.assertEqual({Path(p['path']).stem for batch in plan for p in batch if 'path' in p},set(group))

    def test_preview_and_no_tool_force(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'synthetic.npz'
            _write_synthetic_reference(path,200)
            with np.load(path) as a:
                payload={k:a[k] for k in a.files}
            payload['qpos'][170:,-5]+=.1
            np.savez(path,**payload)
            env=ContactEnv(path,EnvConfig(action_scale=.0005),prior=None,boost=1.75)
            env.reset(horizon_steps=2)
            env.fork=0
            env.boundary[18]=.05
            initial=env.data.qpos.copy()
            u=np.array([.1,.2,.3,.2,.1,.4,.1])
            target=env.preview(u)
            np.testing.assert_array_equal(initial,env.data.qpos)
            np.testing.assert_array_equal(env.u,np.zeros(7))
            obs,_,_,_,_=env.step(u)
            self.assertEqual(obs.shape,(286,))
            np.testing.assert_allclose(env.cell.trace['ctrl'][0],target,atol=1.e-10)
            self.assertFalse(env.data.xfrc_applied.any())
            self.assertFalse(env.data.qfrc_applied.any())
            with self.assertRaises(ValueError):
                env.step(np.zeros(29))
