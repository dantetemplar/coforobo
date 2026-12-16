"""Paired physical roll-ins for the fixed-base privileged oracle, not acceptance."""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial import KDTree

from coforobo.expert.env import EnvConfig, ExpertEnv, HybridCell
from coforobo.expert.policy import ExpertPolicy
from coforobo.expert.reference import CTRL


class ProprioBC:
    """Memory-based regression of five PD commands from encoder q,dq only."""

    def __init__(self, examples: list[Path]):
        x, y = [], []
        for path in examples:
            with np.load(path) as a:
                ctrl = a['ctrl']
                n = len(ctrl)//5
                q = a['qpos'][:n, :45]
                x.append(np.hstack((q, .04*a['qvel'][:n, :45])))
                y.append(ctrl[:5*n].reshape(n, 5, 45) - q[:, None])
        self.tree = KDTree(np.concatenate(x))
        self.delta = np.concatenate(y)

    def predict(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        distance, indices = self.tree.query(np.r_[q, .04*dq], k=8)
        weights = np.exp(-.5*(distance/max(distance[-1], 1e-6))**2)
        return q + np.average(self.delta[indices], axis=0, weights=weights)


class InterventionCell(HybridCell):
    student: ProprioBC | None = None
    open_loop: np.ndarray | None = None
    chunk: np.ndarray

    def command(self, desired, speed):
        if self.open_loop is not None:
            return self.open_loop[self.tick]
        if self.student is None:
            return super().command(desired, speed)
        # Bypass the entire reference tracker, not just its residual. Neither
        # the nominal desired/speed nor the reference index enters predict().
        i = self.tick % 5
        if not i:
            self.chunk = self.student.predict(self.data.qpos[self.pos], self.data.qvel[self.vel])
        previous = self.data.ctrl
        return previous + np.clip(self.chunk[i]-previous, -self.cfg.slew, self.cfg.slew)


class InterventionEnv(ExpertEnv):
    cell_type = InterventionCell


def branch(env: InterventionEnv) -> InterventionEnv:
    """Fork solver, mutable model, bed and controller. Only past samples are shared."""
    c = env.cell
    model = copy.copy(env.model)
    memo = {id(env.model): model, id(env.reference): env.reference,
            id(c.trace): defaultdict(list, {k: list(v) for k, v in c.trace.items()}),
            id(c.fields): list(c.fields)}
    for data in (env.data, c.scratch):
        cloned = mj.MjData(model)
        mj.mj_copyData(cloned, model, data)
        memo[id(data)] = cloned
    return copy.deepcopy(env, memo)


def errors(q, clean):
    # Both free tools, not only the active one. Quaternion signs are arbitrary.
    objects = q[-14:].reshape(2, 7)
    target = clean[-14:].reshape(2, 7)
    displacement = np.linalg.norm(objects[:, :3]-target[:, :3], axis=1)
    dot = (objects[:, 3:]*target[:, 3:]).sum(axis=1)
    return dict(joint_mrad=float(1000*np.max(abs(q[CTRL]-clean[CTRL]))),
                tool_mm=float(1000*displacement.max()),
                rotation_deg=float(np.degrees(2*np.arccos(np.clip(abs(dot), 0., 1.))).max()))


def inside(error, plan):
    return all(value <= plan[key] for key, value in error.items())


def continuation(env, mode, policy, clean, plan):
    c = env.cell
    start = env.tick
    if mode == 'replay':
        c.open_loop = clean['ctrl']
    elif mode not in ('base', 'live', 'frozen'):
        raise ValueError(mode)
    history = []
    max_reaction = 0.
    while not env.done:
        t = env.tick
        quiet = clean['actions'][t//20]
        if mode == 'live':
            if t == start:
                action, label = policy.label(env)
            else:
                action = policy.act(*env.observe())
            if t-start < plan['window_ms']:
                max_reaction = max(max_reaction, float(abs(action-quiet).max()))
        elif mode == 'frozen':
            action = quiet
        else:
            action = np.zeros(len(CTRL))
        env.step(action)
        if mode == 'live' and t == start and len(c.trace['ctrl']) > t:
            np.testing.assert_allclose(label, c.trace['ctrl'][t], atol=1e-10, rtol=0.)
        if not env.failure and env.tick-start <= plan['window_ms']:
            history.append(errors(env.data.qpos, clean['qpos'][env.tick//5]))
    audit = env.report or {}
    count = plan['window_ms']//20
    tail = plan['settle_ms']//20
    settled = len(history) == count and all(inside(err, plan) for err in history[-tail:])
    return dict(stop=env.tick, settled=settled, physical=bool(audit.get('physical')),
                failure=env.failure or audit.get('failure'), audit=audit,
                end_window=history[-1] if len(history) == count else None,
                reaction=max_reaction if mode == 'live' else None)


def trial(scene: str, stage: str, duration: int, plan: dict, reference: Path, bank: Path, checkpoint: Path):
    torch.set_num_threads(1)
    policy = ExpertPolicy(checkpoint)
    env = InterventionEnv(reference, EnvConfig(**policy.meta['env']))
    start = plan['starts'][stage]
    if env.cfg.control_steps != 20 or start % 20 or duration % 20 or duration <= 0:
        raise ValueError('Expected whole 20 ms decisions')
    with np.load(bank/(scene+'.npz')) as data:
        if not json.loads(str(data['audit']))['physical'] or str(data['scene']) != scene:
            raise ValueError('Wrong clean trajectory')
        clean = {k: data[k] for k in ('qpos', 'qvel', 'ctrl', 'actions')}
    env.reset()
    c = env.cell
    assert isinstance(c, InterventionCell)
    # Exact replay of the policy's *residuals* to reproduce the physical
    # prefix including all controller integrators and material history.
    while env.tick < start:
        env.step(clean['actions'][env.tick//20])
        if env.done:
            raise RuntimeError(f'Prefix failed: {env.failure}')
    np.testing.assert_array_equal(env.data.qpos, clean['qpos'][start//5])
    np.testing.assert_array_equal(env.data.qvel, clean['qvel'][start//5])
    np.testing.assert_array_equal(c.trace['ctrl'], clean['ctrl'][:start])
    c.student = ProprioBC([bank/(name+'.npz') for name in plan['train']])
    while env.tick < start+duration and not env.done:
        env.step(np.zeros(len(CTRL)))
    c.student = None
    row: dict = dict(scene=scene, stage=stage, start=start, duration=duration, tick=env.tick,
               student_failure=env.failure, results={})
    if env.done:
        return row  # Never resurrect a terminated trajectory or count it as a save.
    initial = errors(env.data.qpos, clean['qpos'][env.tick//5])
    action, label = policy.label(env)
    row.update(initial=initial, outside=not inside(initial, plan),
               pd_delta_rad=float(abs(label-clean['ctrl'][env.tick]).max()),
               residual_delta=float(abs(action-clean['actions'][env.tick//20]).max()))
    for mode in plan['modes']:
        candidate = branch(env)
        row['results'][mode] = continuation(candidate, mode, policy, clean, plan)
        del candidate
    return row
