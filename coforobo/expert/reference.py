"""State-only expert reference: fixed-torso retargeting of verified teacher labels.

Teacher trajectories were generated on the floating H2 with legacy-gain torque
feedforward.  For the Stage 1b expert the torso is pinned to the world and the
official UNITREE_H2_CFG position servos are used.  The arm trajectories are
re-solved by IK so that both wrist frames follow the original world-space
trajectories while the pelvis stays fixed.  All data here are training-only
privileged references; the student never imports this package.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.util import digest, load

CTRL = np.r_[14, 17:45]          # waist pitch, both arms and both Dex3 hands
ARMS = {'left': np.arange(17, 24), 'right': np.arange(31, 38)}
UPPER = np.arange(17, 45)        # arm + hand servos with velocity feedforward
SIDES = ('left', 'right')


class ArmChain:
    """Batched seven-axis arm FK/IK with a time-varying torso root pose."""

    def __init__(self, model: mj.MjModel, side: str) -> None:
        ids = ARMS[side]
        joints = model.actuator_trnid[ids, 0]
        links = np.r_[model.jnt_bodyid[joints], model.body(side + '_hand_mount').id]
        if not np.array_equal(model.body_parentid[links[1:]], links[:-1]):
            raise ValueError('Arm chain is not serial')
        if not np.allclose(model.jnt_pos[joints], 0.):
            raise ValueError('Unexpected arm joint anchor')
        self.root = int(model.body_parentid[links[0]])
        self.xyz = model.body_pos[links].copy()
        self.basis = Rotation.from_quat(model.body_quat[links][:, [1, 2, 3, 0]]).as_matrix()
        self.axes = model.jnt_axis[joints].copy()
        self.qposadr = model.jnt_qposadr[joints].copy()
        self.dofadr = model.jnt_dofadr[joints].copy()
        self.lo, self.hi = model.actuator_ctrlrange[ids].T.copy()

    def fk(self, q: np.ndarray, p0: np.ndarray, r0: np.ndarray):
        n = len(q)
        p = np.broadcast_to(p0, (n, 3)).copy()
        r = np.broadcast_to(r0, (n, 3, 3)).copy()
        rot = Rotation.from_rotvec((q[:, :, None] * self.axes).reshape(-1, 3)).as_matrix()
        rot = rot.reshape(n, 7, 3, 3)
        pivots, axes = [], []
        for i in range(7):
            p = p + np.einsum('nij,j->ni', r, self.xyz[i])
            r = r @ self.basis[i]
            pivots.append(p.copy())
            axes.append(np.einsum('nij,j->ni', r, self.axes[i]))
            r = r @ rot[:, i]
        p = p + np.einsum('nij,j->ni', r, self.xyz[7])
        r = r @ self.basis[7]
        axes = np.stack(axes, 1)
        linear = np.cross(axes, p[:, None] - np.stack(pivots, 1))
        return p, r, np.concatenate([linear, .12 * axes], axis=2)

    def solve(self, q: np.ndarray, xyz: np.ndarray, orientation: np.ndarray,
              p0: np.ndarray, r0: np.ndarray, margin: float = 0.):
        if not 0. <= margin < .02:
            raise ValueError('Invalid margin')
        lo, hi = self.lo + margin, self.hi - margin
        val = np.clip(q.copy(), lo, hi)
        for _ in range(18):
            p, r, jac = self.fk(val, p0, r0)
            omega = Rotation.from_matrix(orientation @ r.transpose(0, 2, 1)).as_rotvec()
            err = np.column_stack((xyz - p, .12 * omega))
            if np.abs(err).max() < 2e-8:
                break
            delta = np.zeros_like(val)
            full = jac.copy()
            for _ in range(4):
                residual = err - np.einsum('nji,nj->ni', full, delta)
                normal = jac.transpose(0, 2, 1) @ jac + np.eye(6) * 1e-6
                step = (jac @ np.linalg.solve(normal, residual[:, :, None]))[:, :, 0]
                trial = val + delta + step
                clipped = (trial < lo) | (trial > hi)
                delta = trial.clip(lo, hi) - val
                if not clipped.any():
                    break
                full[clipped] = 0.
            val += delta.clip(-.14, .14)
        p, r, _ = self.fk(val, p0, r0)
        pos_mm = np.linalg.norm(p - xyz, axis=1) * 1000
        ang_deg = Rotation.from_matrix(orientation @ r.transpose(0, 2, 1)).magnitude() * 180 / np.pi
        return val, pos_mm, ang_deg


def episode_arrays(source: Path, continuation: Path | None = None):
    source, continuation = Path(source), None if continuation is None else Path(continuation)
    info = load(source / 'initial.json')
    result = load(source / 'result.json')
    with np.load(source / 'world.npz') as data:
        world = {k: data[k] for k in data.files}
    if info.get('scope') == 'bare-oracle-dataset':
        if (continuation is not None or info.get('drives') != 'unitree_rl_lab/teacher_ff'
                or result.get('failure') or not result['diagnosis']['physical']
                or result['samples'] != len(world['nominal']) or result['seed'] != info['domain']['seed']):
            raise ValueError('Unverified single-file oracle')
        # Recover physical labels absent in the branched generator metadata.
        z = world['qpos'][:,55]
        level = 1 - 2*np.square(world['qpos'][:,57:59]).sum(axis=1) > np.cos(np.deg2rad(3))
        high = ((z-z[0] > .110) & level & (world['grip_n'].min(1) > .5)
                & (world['mat_n'] < .1) & (world['fork_n'] < .25))
        stable = world['steady'] & (world['dose'] == 1) & (world['fork_n'] < .25)
        count = np.cumsum(np.r_[0, stable])
        result.update(lift_ms=int(np.flatnonzero(z > z[0]+.003)[0]), high_level_ms=int(np.flatnonzero(high)[0]),
                      fork_ms=int(np.flatnonzero(world['fork_n'] > .25)[0]),
                      return_tick=int(np.flatnonzero(count[1500:]-count[:-1500] == 1500)[0])+1500)
    if continuation is not None:
        with np.load(continuation / 'world.npz') as data:
            cont = {k: data[k] for k in data.files}
        report = load(continuation / 'report.json')
        link = load(continuation / 'source.json')
        source_len = len(world['nominal'])
        if (info.get('drives') != 'unitree_rl_lab' or not result.get('landed') or result.get('failure')
                or link.get('world') != digest(source / 'world.npz') or report.get('exact') != source_len
                or report.get('failure') or not report.get('diagnosis', {}).get('physical')
                or report.get('seed') != info['domain']['seed'] or report.get('samples') != len(cont['nominal'])):
            raise ValueError('Expected a verified official landing and matching physical continuation')
        if len(cont['nominal']) == 0 or abs(cont['nominal'][0] - world['nominal'][-1]).max() > 1e-9:
            raise ValueError('Reference command discontinuity')
        if 'end_qpos' in world and np.abs(cont['qpos'][0] - world['end_qpos']).max() > 1e-7:
            raise ValueError('Reference state discontinuity')
        if not np.allclose(cont['qvel'][0], world['end_qvel'], atol=1e-8, rtol=0.):
            raise ValueError('Reference velocity discontinuity')
        # Keep the loose surface at landing, not the final compressed puck.
        for key, value in cont.items():
            if key in ('fields', 'final_surface', 'spill', 'end_qpos', 'end_qvel'):
                continue
            if key in world and world[key].shape == value.shape:
                world[key] = np.concatenate([world[key], value], axis=0)
            elif key in world and world[key].ndim and value.ndim and world[key].shape[1:] == value.shape[1:]:
                world[key] = np.concatenate([world[key], value], axis=0)

        stages = {}
        for key in ('lift_ms', 'high_level_ms', 'fork_ms', 'return_tick'):
            if key in result and result[key] is not None:
                stages[key] = int(result[key])
        stages['land'] = int(source_len)
        for key, tick in report.get('stages', {}).items():
            stages[key] = int(tick)
    else:
        source_len = len(world['nominal'])
        stages = {}
        for key in ('lift_ms', 'high_level_ms', 'fork_ms', 'return_tick'):
            if key in result and result[key] is not None:
                stages[key] = int(result[key])
    if info.get('scope') == 'bare-oracle-dataset':
        stages['land'] = int(info['branch']['stages']['landing_tick'])
    world['spill'] = np.asarray(world.get('spill', 0.))
    meta = dict(domain=info['domain'], tool=info.get('tool'), source=str(source),
                continuation=None if continuation is None else str(continuation),
                source_len=int(source_len), stages=stages,
                lift_ms=int(result.get('lift_ms', 0) or 0),
                return_tick=int(result.get('return_tick') or 0))
    return meta, world


def build_fixed_reference(source: Path, continuation: Path | None = None,
                          destination: Path | None = None, stride: int = 5) -> Path | None:
    meta, world = episode_arrays(source, continuation)
    cfg = BareStation.from_record(meta['domain'])
    flex, _ = cfg.build()
    fixed, _ = cfg.build(fixed=True)
    drives.apply(flex)
    drives.apply(fixed)
    qpos = world['qpos']
    qvel = world['qvel']
    nominal = world['nominal']
    length = len(nominal)
    ticks = np.unique(np.r_[0:length:stride, length-1])
    flex_data = mj.MjData(flex)
    fixed_data = mj.MjData(fixed)
    chains = {side: ArmChain(fixed, side) for side in SIDES}
    flex_sides = {side: flex.body(side + '_hand_mount').id for side in SIDES}
    # Root (torso) pose under the pinned pelvis for every sampled instant.
    root = {side: (np.zeros((len(ticks), 3)), np.zeros((len(ticks), 3, 3))) for side in SIDES}
    targets = {side: (np.zeros((len(ticks), 3)), np.zeros((len(ticks), 3, 3))) for side in SIDES}
    seeds = {side: np.zeros((len(ticks), 7)) for side in SIDES}
    for i, t in enumerate(ticks):
        flex_data.qpos[:] = qpos[t]
        mj.mj_kinematics(flex, flex_data)
        fixed_data.qpos[:] = fixed.qpos0
        # No floating base in the fixed model: robot joints occupy qpos 0..44.
        fixed_data.qpos[:45] = qpos[t, 7:52]
        mj.mj_kinematics(fixed, fixed_data)
        for side in SIDES:
            p = chains[side]
            root[side][0][i] = fixed_data.xpos[p.root]
            root[side][1][i] = fixed_data.xmat[p.root].reshape(3, 3)
            bid = flex_sides[side]
            targets[side][0][i] = flex_data.xpos[bid]
            targets[side][1][i] = flex_data.xmat[bid].reshape(3, 3)
        for side in SIDES:
            seeds[side][i] = qpos[t, 7 + chains[side].qposadr]
    solved = {}
    for side in SIDES:
        p = chains[side]
        val, pos_mm, ang = p.solve(seeds[side], targets[side][0], targets[side][1],
                                   root[side][0], root[side][1])
        print(side, 'IK max mm/deg', float(pos_mm.max()), float(ang.max()), flush=True)
        if pos_mm.max() > .75 or ang.max() > .25:
            raise ValueError('Fixed-torso retargeting failed tolerance')
        solved[side] = val
    all_ticks = np.arange(length)
    qpos_fixed = qpos[:, 7:].copy()
    nominal_fixed = nominal.copy()
    qvel_fixed = qvel[:, 6:].copy()
    for side in SIDES:
        p = chains[side]
        spline = CubicSpline(ticks, solved[side], axis=0)
        arm_q = spline(all_ticks)
        qpos_fixed[:, p.qposadr] = arm_q
        target = gaussian_filter1d(arm_q, 2.0, axis=0, mode='nearest')
        target[0], target[-1] = arm_q[0], arm_q[-1]
        # Keep the command trajectory within the policy slew envelope.
        delta = np.diff(target, axis=0)
        peak = float(np.abs(delta).max())
        if peak > .0035:
            raise ValueError('Fixed reference command jumps: %.5f rad/ms' % peak)
        nominal_fixed[:, ARMS[side]] = target
        velocity = gaussian_filter1d(arm_q, 5.0, axis=0, order=1, mode='nearest') / .001
        qvel_fixed[:, p.dofadr] = velocity
    # Only the teacher uses retargeted states; tools are never attached.
    payload: dict = dict(
        domain=json.dumps(meta['domain']), meta=json.dumps(meta),
        fields=world.get('fields', np.zeros((1, 1))),
        final_surface=world.get('final_surface', np.zeros(1)),
        source_len=np.asarray(meta['source_len']),
        stages=json.dumps(meta['stages']),
        lift_ms=np.asarray(meta['lift_ms']), return_tick=np.asarray(meta['return_tick']),
        nominal=nominal_fixed, qpos=qpos_fixed, qvel=qvel_fixed,
    )
    copy_keys = ('grip_n', 'base_n', 'handle_mat_n', 'mat_n', 'park_n', 'right_n', 'palm_n',
                 'tamp_n', 'patch_n', 'shear_n', 'fork_pads_n', 'fork_n', 'pad_n', 'dose',
                 'depth', 'travel', 'basket_xyz', 'steady')
    for key in copy_keys:
        if key in world:
            payload[key] = world[key]
    if destination is None:
        raise ValueError('Missing destination')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as handle:
        np.savez_compressed(handle, **payload)
    return destination


class Reference:
    """Loaded fixed-torso reference with per-tick teacher labels and contacts."""

    nominal: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    grip_n: np.ndarray
    dose: np.ndarray
    steady: np.ndarray
    fork_n: np.ndarray
    travel: np.ndarray
    pad_n: np.ndarray
    basket_xyz: np.ndarray
    tamp_n: np.ndarray
    depth: np.ndarray
    right_n: np.ndarray

    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as data:
            self.domain = json.loads(str(data['domain']))
            self.meta = json.loads(str(data['meta']))
            self.stages = json.loads(str(data['stages']))
            self.fields = data['fields']
            self.final_surface = data['final_surface']
            self.source_len = int(data['source_len'])
            self.lift_ms = int(data['lift_ms'])
            self.return_tick = int(data['return_tick'])
            for key in ('nominal', 'qpos', 'qvel', 'grip_n', 'base_n', 'handle_mat_n', 'mat_n',
                        'park_n', 'right_n', 'palm_n', 'tamp_n', 'patch_n', 'shear_n',
                        'fork_pads_n', 'fork_n', 'pad_n', 'dose', 'depth', 'travel',
                        'basket_xyz', 'steady'):
                if key in data.files:
                    setattr(self, key, data[key])
        self.length = len(self.nominal)
        if self.qpos.shape != (self.length, 60) or self.qvel.shape != (self.length, 58):
            raise ValueError('Rebuild reference for the fixed pelvis (60 qpos, 58 qvel)')
        self.picked_tick = int(self.stages.get('high_level_ms', self.lift_ms)) + 1
        if not self.return_tick:
            self.return_tick = self.length + 1
        if hasattr(self, 'depth') and self.depth.size:
            active = np.flatnonzero((self.depth.max(axis=1) > 0) | (self.tamp_n > 0)) \
                if hasattr(self, 'tamp_n') else np.flatnonzero(self.depth.max(axis=1) > 0)
            self.first_depth_tick = int(active[0]) if len(active) else self.length
        else:
            self.first_depth_tick = self.length

    def bind(self, model: mj.MjModel) -> None:
        """Cache model-specific joint indices and actuator-ordered references."""
        self.pos = model.jnt_qposadr[model.actuator_trnid[:, 0]].copy()
        self.vel = model.jnt_dofadr[model.actuator_trnid[:, 0]].copy()
        self.floor_z = float(model.qpos0[model.joint('portafilter').qposadr.item() + 2])
        self.level_z = float(model.geom('mat').pos[2] + model.geom('mat').size[2]
                             + model.geom('basket_base').size[1] - model.geom('basket_base').pos[2])
        self.mass0 = float(model.body('basket').mass.item())
        self.ipos0 = model.body('basket').ipos.copy()
        self.inertia0 = model.body('basket').inertia.copy()
        qv = self.qvel.copy()
        smooth = gaussian_filter1d(qv, 20., axis=0, mode='nearest')
        acc = gaussian_filter1d(np.gradient(smooth, .001, axis=0), 10., axis=0, mode='nearest')
        self.qacc = np.clip(acc, -300., 300.)
