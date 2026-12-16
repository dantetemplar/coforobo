"""Short, data-free checks of the autonomous actor and its training objective."""
from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix

from coforobo.expert.solo import DIM, SCHEMA, Solo, physical_basis
from experiments.student.solo_train import advantages, optimize, outcome, read_batch, surrogate
from experiments.student.vision_intervention import ridge_probe


class SoloTests(unittest.TestCase):
    def test_only_sensor_history_and_single_head(self):
        self.assertEqual(list(inspect.signature(Solo.act).parameters),
                         ['self','previous','encoders','touch','rng'])
        keys = np.zeros((10,4,3,45))
        keys[0,:,1,0] = np.arange(4)
        head = np.zeros((4,18,DIM))
        head[:,0,:-4] = np.arange(4)[:,None]*.01
        head[:,10,29] = .02  # left fingertip to finger target
        head[:,0,-4:] = [2.,-2.,-.05,.4]
        v = np.random.default_rng(42).integers(0,255,(2,92,92),dtype=np.uint8)
        z = np.zeros(45)
        with tempfile.TemporaryDirectory() as tmp, patch('coforobo.control.relative_servo.Arms'):
            path = Path(tmp)/'unit.npz'
            for i in [np.arange(4),np.array([3,1,0,2])]:
                np.savez(path,schema=SCHEMA,enc_keys=keys[:,i],enc_lags=[1],enc_order=np.arange(45),
                         enc_centers=[[46,46]]*2,enc_templates=v,enc_mean=z[:3],enc_scale=np.ones(3),
                         head=head[i],gain_keys=['lock'],gains=[0.])
                actor = Solo(path)
                with self.assertRaises(RuntimeError):
                    actor.act(z,z,np.zeros(66))
                actor.observe(v)
                for reading in (3,1,1,0):
                    a,_ = actor.act(z,np.eye(45)[0]*reading,np.zeros(66))
                    np.testing.assert_allclose(a,.01*reading)
                b,_ = actor.act(z,z,np.ones(66))
                self.assertGreater(b[0,29],.01)
                self.assertEqual(actor.servo.g.squeeze,0.)
                self.assertEqual(actor.servo.g.bx,.4)
                self.assertEqual(actor.servo.g.orient,.05)

    def test_whitening_and_exact_gaussian_ratio(self):
        rng = np.random.default_rng(81)
        eps = rng.standard_normal((4,DIM))
        mu = rng.normal(0.,.002,eps.shape)
        np.testing.assert_allclose(physical_basis(eps+mu),physical_basis(eps)+physical_basis(mu),atol=1.e-14)
        adv = np.array([.25,-.6,.02,-.25])
        gradient,stats = surrogate(mu,eps,adv)
        self.assertEqual(stats['clip'],0.)
        delta = np.zeros_like(mu)
        delta[0,5] = 1.e-6
        d = (surrogate(mu+delta,eps,adv)[1]['objective']-surrogate(mu-delta,eps,adv)[1]['objective'])/2.e-6
        self.assertAlmostEqual(d,gradient[0,5]/4,places=7)
        grad,s = surrogate(np.ones((2,1)),np.array([[2.],[-1.]]),np.array([1.,-1.]))
        self.assertEqual(s['clip'],1.)
        np.testing.assert_array_equal(grad,0.)

    def test_terminal_credit_and_ppo(self):
        a = advantages([1,0,1],[610,2,610])
        np.testing.assert_array_equal(a[:610],.5)
        np.testing.assert_array_equal(a[610:612],-1.)
        np.testing.assert_array_equal(a[612:],.5)
        rng = np.random.default_rng(21)
        h = csr_matrix(rng.normal(size=(36,5)))
        eps = rng.normal(size=(36,DIM))
        with self.assertRaises(ValueError):
            optimize(h,eps,advantages([0,0],[18,18]))
        update,trace = optimize(h,eps,advantages([1,0],[18,18]))
        self.assertTrue(np.all(np.linalg.norm(physical_basis(update),axis=0)>0.))
        self.assertGreater(trace[-1]['objective'],0.)
        self.assertLessEqual(trace[-1]['kl'],.015)
        self.assertLessEqual(trace[-1]['max_kl'],.25)

    def test_no_eval_seed_or_off_policy_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed,sha in [(1300000000,'current'),(0,'wrong')]:
                (root/'plan.json').write_text(json.dumps(dict(seeds=[seed],sha256=sha,sample=True,blind=False)))
                with self.assertRaises(ValueError):
                    read_batch(root,'current',(4,18,DIM))

    def test_rejected_last_command_is_not_a_pass(self):
        audit = dict(physical=False,samples=45678,failure='Unexpected contact at 45.679: rim')
        self.assertFalse(outcome(dict(steps=45679,audit=audit)))
        with self.assertRaises(ValueError):
            outcome(dict(steps=61000,audit=dict(samples=60999,physical=True,failure=None)))
        with self.assertRaises(ValueError):
            outcome(dict(steps=45680,audit=audit))

    def test_ridge_uses_training_center(self):
        x = torch.arange(20).float()[:,None]
        self.assertLess(ridge_probe(x,x+5.,x,x+5.),100.)
        self.assertGreater(ridge_probe(x*0.,x*0.,x,x+5.),1000.)
