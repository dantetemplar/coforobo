"""Tests for the Stage 1b state-space PPO expert scaffolding (fast, no large artifacts)."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from coforobo_h2 import drives

from coforobo.env.bare import BareStation
from coforobo.expert.env import EnvConfig, ExpertEnv
from coforobo.expert.policy import ActorCritic, ExpertPolicy, NetConfig, RunningNorm, save_policy
from coforobo.expert.ppo import VecExpert, gae
from coforobo.expert.reference import CTRL, ArmChain, Reference
from coforobo.policy.pickup_bc import park


def _domains():
    cfg = BareStation.draw(20261215)
    model, bed = cfg.build(fixed=True)
    drives.apply(model)
    data = mj.MjData(model)
    initial = park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()] = .83
    data.qpos[:] = initial
    mj.mj_forward(model, data)
    return cfg, model, bed, data


def _write_synthetic_reference(path: Path, ticks: int = 60) -> None:
    cfg, model, bed, data = _domains()
    pos = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    nominal = np.tile(data.qpos[pos], (ticks, 1))
    qpos = np.tile(data.qpos, (ticks, 1))
    qvel = np.zeros((ticks, model.nv))
    surface = bed.surface()
    fields = np.tile(surface, (3, 1))
    payload: dict = dict(
        domain=json.dumps(json.loads(json.dumps(asdict(cfg)))),
        meta=json.dumps(dict(source='synthetic', source_len=ticks, stages={})),
        fields=fields, final_surface=surface, source_len=np.asarray(ticks),
        stages=json.dumps({'finish': ticks - 1}),
        lift_ms=np.asarray(ticks - 1), return_tick=np.asarray(ticks - 1),
        nominal=nominal, qpos=qpos, qvel=qvel,
        grip_n=np.zeros((ticks, 3)), base_n=np.zeros(ticks), handle_mat_n=np.zeros(ticks),
        mat_n=np.zeros(ticks), park_n=np.zeros(ticks), right_n=np.zeros((ticks, 3)),
        palm_n=np.zeros(ticks), tamp_n=np.zeros(ticks), patch_n=np.zeros((ticks, 7)),
        shear_n=np.zeros(ticks), fork_pads_n=np.zeros((ticks, 2)), fork_n=np.zeros(ticks),
        pad_n=np.zeros(ticks), dose=np.zeros(ticks), depth=np.zeros((ticks, 7)),
        travel=np.zeros(ticks), basket_xyz=np.tile(data.xpos[model.body('basket').id], (ticks, 1)),
        steady=np.zeros(ticks, dtype=bool),
    )
    with path.open('xb') as handle:
        np.savez_compressed(handle, **payload)


class ExpertScaffold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bootstrap_does_not_cross_reset(self):
        adv = gae(np.array([1., 2., 50.]), np.zeros(3), np.array([0., 4., 7.]),
                  np.array([0., 0., 1.]), np.array([0., 1., 1.]), .5, 1.)
        np.testing.assert_allclose(adv, [3., 4., 50.])

    def test_arm_chain_roundtrip(self):
        _, model, _, data = _domains()
        chain = ArmChain(model, 'left')
        q = data.qpos[chain.qposadr][None] + np.array([[.05, -.04, .03, .02, -.02, .01, -.01]])
        root = data.xpos[chain.root][None]
        rot = data.xmat[chain.root].reshape(1, 3, 3)
        target, orientation, _ = chain.fk(q, root, rot)
        _, mm, deg = chain.solve(q + .01, target, orientation, root, rot)
        self.assertLess(float(mm.max()), .01)
        self.assertLess(float(deg.max()), .01)

    def test_shared_process_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ref.npz'
            _write_synthetic_reference(path)
            with patch('coforobo.expert.ppo.policy_device',return_value='cuda:0'):
                vec = VecExpert([path],1,EnvConfig())
            try:
                self.assertFalse(vec.procs)
                params = dict(tick=0,horizon_steps=1)
                obs,priv,_ = vec.reset_all([params])
                _,_,reward,done,_ = vec.step(np.zeros((1,len(CTRL))))
                self.assertTrue(done[0] and np.isfinite(reward[0]))
                first = vec.sessions[0].env.cell.physics
                x,p,_ = vec.reset_one(0,params)
                self.assertIs(first,vec.sessions[0].env.cell.physics)
                np.testing.assert_array_equal(x,obs[0])
                np.testing.assert_array_equal(p,priv[0])
            finally:
                vec.close()

    def test_env_and_policy_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref_path = Path(tmp) / 'ref.npz'
            _write_synthetic_reference(ref_path)
            reference = Reference(ref_path)
            self.assertEqual(reference.length, 60)
            env = ExpertEnv(ref_path, EnvConfig())
            obs, info = env.reset(tick=0, horizon_steps=2, seed=1)
            self.assertEqual(obs.shape, (276,))
            self.assertEqual(env.model.nq, 60)
            self.assertEqual(env.model.neq, 0)
            self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(info['tick'], 0)
            priv = env.observe()[1]
            self.assertTrue(np.isfinite(priv).all())
            total = 0.
            done = False
            for _ in range(2):
                obs, priv, reward, done, info = env.step(np.zeros(len(CTRL)))
                total += reward
                self.assertTrue(np.isfinite(reward))
            self.assertTrue(done)
            self.assertTrue(np.isfinite(total))
            self.assertFalse(info['terminal'])
            self.assertIsNone(env.report)
            with self.assertRaises(RuntimeError):
                env.step(np.zeros(len(CTRL)))
            cfg = NetConfig(obs_dim=obs.shape[0], priv_dim=priv.shape[0], act_dim=len(CTRL), hidden=32)
            model = ActorCritic(cfg)
            obs_norm, priv_norm = RunningNorm(cfg.obs_dim), RunningNorm(cfg.priv_dim)
            obs_norm.update(obs[None])
            priv_norm.update(priv[None])
            checkpoint = Path(tmp) / 'policy.pt'
            save_policy(checkpoint, model, obs_norm, priv_norm,
                        dict(controller='hybrid-v1', env=asdict(env.cfg)))
            policy = ExpertPolicy(checkpoint)
            action = policy.act(obs, priv)
            self.assertEqual(action.shape, (len(CTRL),))
            self.assertTrue(np.isfinite(action).all())
            self.assertLessEqual(float(np.abs(action).max()), 1.)
            env.reset()
            positive = env.preview(np.ones(len(CTRL)))
            negative = env.preview(-np.ones(len(CTRL)))
            for group in (slice(17,24), slice(24,31), slice(31,38), slice(38,45)):
                self.assertGreater(float(np.max(abs(positive[group]-negative[group]))), 1e-8)
            env.step(np.full(len(CTRL), .3))  # deliberately non-expert roll-in
            state = env.data.qpos.copy()
            residual, target = policy.label(env)
            np.testing.assert_array_equal(env.data.qpos, state)
            self.assertEqual(env.tick, 20)
            env.step(residual)
            np.testing.assert_allclose(target, env.cell.trace['ctrl'][20], atol=1e-10)
            _, _, reward, done, info = env.step(residual)
            self.assertTrue(done and info['terminal'])
            assert env.report is not None
            self.assertFalse(env.report['physical'])
            self.assertLess(reward, 0.)
            self.assertEqual(env.model.opt.disableflags, 0)


if __name__ == '__main__':
    unittest.main()
