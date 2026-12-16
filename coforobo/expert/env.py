"""Privileged fixed-pelvis MuJoCo teacher. Never imported by the student.

The 50 Hz policy offsets the equilibrium of a 1 kHz computed-torque arm
tracker and the Dex3 position targets. Only the scratch inverse problem is
contact-free. BareCell owns the actual contact physics, powder and referee.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.audit.bare_score import evaluate
from coforobo.env.bare import BareCell, BareStation
from coforobo.env.bed import FLOOR
from coforobo.env.press_cell import Grounds
from coforobo.expert.reference import CTRL, Reference
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError

HANDS = np.r_[24:31, 38:45]
ARM = np.r_[14, 17:24, 31:38]


@dataclass(frozen=True)
class EnvConfig:
    action_scale: float = .0015  # radians, before the inner loop
    control_steps: int = 20
    slew: float = .0039
    max_deviation: float = .35
    kp: float = 3000.  # acceleration feedback, not actuator stiffness
    kd: float = 180.

    def __post_init__(self):
        if not (0 < self.action_scale <= .02 and 0 < self.slew <= .004 and 1 <= self.control_steps <= 100):
            raise ValueError('Invalid expert action bounds')


class HybridCell(BareCell):
    """Use the unmodified station guards without a floating-base estimator."""

    tick: int
    reference: Reference

    def _init_feedback(self, model: mj.MjModel) -> None:
        self.scratch = mj.MjData(model)
        self.offset = np.zeros(model.nu)
        self.jac = np.empty((3, model.nv))
        self.angular = np.empty_like(self.jac)
        self.center = np.zeros(2)
        self.alignment = np.zeros(7)
        self.mount = model.body('right_hand_mount').id
        self.left = model.body('left_hand_mount').id
        self.preload = 0.
        self.cfg = EnvConfig()

    def _latch_feedback(self) -> None:
        # No camera, taxels or packet history for this training-only plant.
        pass

    def command(self, desired: np.ndarray, speed: np.ndarray) -> np.ndarray:
        m, d, s = self.model, self.data, self.scratch
        ref, t = self.reference, self.tick
        s.qpos[:] = d.qpos
        s.qvel[:] = d.qvel
        # Fine centring is geometric feedback, not a phase switch. The
        # commanded tamper axis should intersect the live basket centre.
        rel = d.qpos[-7:-4] - d.qpos[-14:-11]
        if abs(rel[2]) < .02 and rel[:2] @ rel[:2] < .000064:
            if t % 5 == 0:
                mat = d.body('basket').xmat.reshape(3, 3)
                error = mat[:, :2] @ (mat.T @ rel)[:2]
                # Avoid integral wind-up against the static friction of the puck.
                rate = .005 if ref.tamp_n[t] > .5 else .08
                self.center[:] = np.clip(self.center - rate*error[:2], -.0015, .0015)
                mj.mj_jac(m, d, self.jac, self.angular, d.qpos[-7:-4], self.mount)
                jac = np.vstack([self.jac, .10*self.angular])[:, self.vel[31:38]]
                delta = np.zeros(6)
                delta[:2] = self.center - 1.6*error[:2]
                self.alignment[:] = jac.T @ np.linalg.solve(jac @ jac.T + .00008*np.eye(6), delta)
        else:
            self.center *= .98
            self.alignment *= .98
        s_acc = self.cfg.kp * self.alignment
        flags = m.opt.disableflags
        try:
            # Inverse dynamics with contacts would try to cancel the grip.
            m.opt.disableflags = flags | int(mj.mjtDisableBit.mjDSBL_CONTACT)
            s.qacc.fill(0.)
            s.qacc[self.vel] = (ref.qacc[t, self.vel]
                                + self.cfg.kp * (ref.qpos[t, self.pos] + self.offset - d.qpos[self.pos])
                                + self.cfg.kd * (ref.qvel[t, self.vel] - d.qvel[self.vel]))
            s.qacc[self.vel[31:38]] += s_acc
            mj.mj_inverse(m, s)
        finally:
            m.opt.disableflags = flags
        tau = s.qfrc_inverse[self.vel].copy()
        # Expected reaction on the tamper, mapped to the wrist at the tool
        # centre. The tool itself stays free, with no external force applied.
        if ref.tamp_n[t] > 0.:
            mj.mj_jac(m, d, self.jac, None, d.qpos[-7:-4], self.mount)
            tau -= self.jac[2, self.vel] * (1.08*ref.tamp_n[t])
        # A low-bandwidth preload keeps the basket seated after a real
        # landing; never add a constraint or apply force to the tool.
        if self.returned and self.trace['base_n'] and d.qpos[-12] < self.level_z + .001:
            load = self.trace['base_n'][-1]
            self.preload = float(np.clip(self.preload + .008*(4.0-load), 0., 3.))
            # Include the handle lever arm: a force through the wrist alone
            # can rotate the free basket off the mat instead of seating it.
            mj.mj_jac(m, d, self.jac, None, d.qpos[-14:-11], self.left)
            tau -= self.jac[2, self.vel] * self.preload
        ctrl = d.qpos[self.pos] + (tau + self.kv * d.qvel[self.vel]) / self.kp
        # Hold the legs at neutral. They remain collidable and actuated.
        ctrl[:12] = desired[:12]
        h = HANDS
        ctrl[h] = desired[h] + (d.qfrc_bias[self.vel[h]] + self.kv[h] * speed[h]) / self.kp[h]
        return ctrl


def opposition(model: mj.MjModel, data: mj.MjData, tips: list[int], surface: int) -> float:
    """Nearest surface directions, with the thumb opposite both other tips."""
    directions = []
    segment = np.empty(6)
    gate = 1.
    for tip in tips:
        distance = mj.mj_geomDistance(model, data, surface, tip, .04, segment)
        if distance >= .04:
            return 0.
        gate = min(gate, 1. - max(0., distance) / .04)
        v = segment[3:] - segment[:3]
        directions.append(v / max(1e-9, np.linalg.norm(v)))
    thumb, middle, index = directions
    error = .5 + .25 * thumb @ (middle + index)
    return float(gate * np.exp(-6 * gate * error))


class ExpertEnv:
    cell_type = HybridCell

    def __init__(self, reference_path: Path | str, config: EnvConfig | None = None):
        self.cfg = config or EnvConfig()
        ref = self.reference = Reference(reference_path)
        self.domain = BareStation.from_record(ref.domain)
        self.model, _ = self.domain.build(fixed=True)
        m = self.model
        drives.apply(m)
        ref.bind(m)
        self.initial = park(m)
        self.initial[m.joint('head_pitch_joint').qposadr.item()] = .82
        self.lo, self.hi = m.actuator_ctrlrange.T
        self.ctrl_pos, self.ctrl_vel = ref.pos[CTRL], ref.vel[CTRL]
        self.tips = [[m.geom('finger_pad' if (side, digit) == ('right','index_1') else
                             f'shell_{side}_hand_{digit}_link_3').id
                      for digit in ('thumb_2', 'middle_1', 'index_1')] for side in ('left', 'right')]
        self.surfaces = [m.geom(name).id for name in ('handle', 'tamper_knob')]
        self.scale = np.full(45, self.cfg.action_scale)
        self.scale[HANDS] = np.minimum(self.scale[HANDS], .4*m.actuator_forcerange[HANDS, 1]/m.actuator_gainprm[HANDS, 0])
        self.scale[14] *= .3

    def _restore(self, t: int, bed: Grounds) -> None:
        """Reference-state initialization only, never called during a rollout."""
        c, ref = self.cell, self.reference
        d = c.data
        d.qpos[:] = ref.qpos[t]
        d.qvel[:] = ref.qvel[t]
        d.time = .001*t
        c.prev = ref.nominal[t-1].copy()
        c.picked = t >= ref.picked_tick
        c.returned = t >= ref.return_tick
        c.return_tick = ref.return_tick if c.returned else None
        c.dose = float(ref.dose[t-1])
        c.fill_steps = round(c.dose * 3500)
        c.pressed_steps = 0
        c.stable = 0
        for k in range(t-1, max(-1, t-1501), -1):
            if not (ref.steady[k] and ref.dose[k] == 1 and ref.fork_n[k] < .25):
                break
            c.stable += 1
        for k in range(t-1, max(-1, t-81), -1):
            if not (ref.pad_n[k] > .2 and ref.travel[k] >= .004 and ref.fork_n[k] > .25):
                break
            c.pressed_steps += 1
        if bed.grains is not None:
            # A height snapshot alone cannot recover in-flight mass, particle
            # velocities or emission RNG. Replay the deterministic material
            # steps, stopping transport when the reference press binds the bed.
            pouring = np.flatnonzero(ref.dose[:t])
            first = max(10, (int(pouring[0])//10-1)*10) if len(pouring) else max(10, (t//10-1)*10)
            mat = np.empty(9)
            for k in range(first, min(t, ref.first_depth_tick)+1, 10):
                mj.mju_quat2Mat(mat, ref.qpos[k-1, -11:-7])
                bed.integrate(k, ref.dose[k-1], ref.basket_xyz[k-1], mat.reshape(3, 3), d.site('dose_target').xpos)
        else:
            # fields[k] is the loose surface *before* step k*100. Reintegrate
            # the remaining deposition instead of rescaling a partially filled bed.
            anchor = t//100*100 if t < ref.source_len else ref.source_len
            surface = ref.fields[anchor//100] if anchor < ref.source_len else ref.final_surface
            bed.h[:] = np.maximum(0., surface - FLOOR)
            bed.fill = float(ref.dose[anchor-1]) if anchor else 0.
            bed.lost = max(0., bed.fill - float(bed.h.sum())/bed.capacity)
            bed.update_heights()
            if anchor >= 20:
                bed.last = ref.basket_xyz[anchor-1].copy()
                bed.vel = 100*(bed.last - ref.basket_xyz[anchor-11])
            if anchor < ref.source_len:
                for k in range(anchor+10, t+1, 10):
                    mat = np.empty(9)
                    mj.mju_quat2Mat(mat, ref.qpos[k-1, -11:-7])
                    bed.integrate(k, ref.dose[k-1], ref.basket_xyz[k-1], mat.reshape(3, 3), d.site('dose_target').xpos)
        bed.depth[:] = ref.depth[t]
        bed.bound = t > ref.first_depth_tick
        bed.apply(c.model, c.dose)
        c.payload()

    def reset(self, tick: int = 0, horizon_steps: int | None = None, *, noise: float = 0.,
              vel_noise: float = 0., seed: int | None = None,
              pushes: list[dict] | None = None):
        ref, m = self.reference, self.model
        if not 0 <= tick < ref.length or (horizon_steps is not None and horizon_steps < 1):
            raise ValueError('Invalid expert window')
        self.start_tick = self.tick = tick
        self.end_tick = min(ref.length, tick + horizon_steps*self.cfg.control_steps) if horizon_steps else ref.length
        self.failure = None
        self.done = False
        self.report = None
        self.last_action = np.zeros(len(CTRL))
        body = m.body('basket')
        body.mass[0], body.ipos[:], body.inertia[:] = ref.mass0, ref.ipos0, ref.inertia0
        bed = self.domain.material()
        bed.apply(m, 0.)
        previous = getattr(self,'cell',None)
        c = self.cell = self.cell_type(self.domain, m, bed, self.initial)
        if previous is not None and previous.physics.name == c.physics.name:
            # Keep compiled graphs for the same model. begin() uploads the new
            # state and rebuilds collision pairs if the bed changed topology.
            c.physics = previous.physics
        c.cfg, c.reference = self.cfg, ref
        d = self.data = c.data
        mj.mj_forward(m, d)
        if tick:
            self._restore(tick, bed)
        # No pose jitter in contact: use physical impulses for recovery.
        if noise or vel_noise:
            if tick >= ref.lift_ms or ref.grip_n[tick].max() > 0:
                raise ValueError('Use pushes, not state jitter, during grasp')
            rng = np.random.default_rng(seed)
            ids = ref.pos[ARM]
            d.qpos[ids] = np.clip(d.qpos[ids] + rng.normal(0., noise, len(ids)), self.lo[ARM], self.hi[ARM])
            d.qvel[ref.vel[ARM]] += rng.normal(0., vel_noise, len(ids))
        self.pushes = []
        for p in pushes or ():
            start = tick + int(p['at'])
            self.pushes.append((start, start+int(p['duration']), m.body(p['body']).id, np.asarray(p['force'])))
        self.peak = 0.
        self.events = set()
        if tick:
            # Never pay for events inherited from a reset.
            if c.picked:
                self.events.add('pickup')
            if ref.fork_n[:tick].max() > .25:
                self.events.add('fork')
            if c.dose == 1.:
                self.events.add('dose')
            if c.returned:
                self.events.add('return')
            if tick >= ref.source_len:
                self.events.add('landing')
            if ref.qpos[:tick, -5].max() > self.initial[-5] + .09:
                self.events.add('carry')
        self.press_ms = 0
        self.park_ms = 0
        self.max_offset = 0.
        return self.observe()[0], {'tick': tick}

    def observe(self):
        """Privileged oracle: live state relative to the requested reference goal."""
        c, d, ref = self.cell, self.data, self.reference
        k = min(self.tick, ref.length-1)
        q, dq = d.qpos[self.ctrl_pos], d.qvel[self.ctrl_vel]
        qr, dqr = ref.qpos[k, self.ctrl_pos], ref.qvel[k, self.ctrl_vel]
        ahead = ref.qpos[min(k+50, ref.length-1), self.ctrl_pos]-qr
        loads = np.zeros(13)
        if c.trace['ctrl'] and not self.failure:
            w = c.trace
            loads = np.r_[w['grip_n'][-1], w['right_n'][-1], w['fork_pads_n'][-1],
                          [w[key][-1] for key in ('base_n','pad_n','palm_n','tamp_n','park_n')]]
        tools = d.qpos[-14:] - ref.qpos[k, -14:]
        relative = d.qpos[-7:-4] - d.qpos[-14:-11]
        obs = np.concatenate([q, dq, qr, dqr, qr-q, dqr-dq, ahead, self.last_action,
                              tools, relative, d.qvel[-12:], loads, [c.dose, ref.tamp_n[k]]])
        priv = np.r_[d.qpos[:45], d.qvel[:45], c.powder.depth, c.powder.lost, c.picked, c.returned]
        return obs.astype('f'), priv.astype('f')

    def _event_reward(self) -> float:
        c, w = self.cell, self.cell.trace
        tamp = float(w['tool_forces'][-1][2, 2])
        self.peak = max(self.peak, tamp)
        height = w['qpos'][-1][-5] - self.initial[-5]
        grip = w['grip_n'][-1].min() > .5
        support = grip and w['base_n'][-1] > .5 and not w['handle_mat_n'][-1]
        right = w['right_n'][-1].sum() + w['palm_n'][-1]
        if tamp > .5:
            mat = c.data.body('basket').xmat.reshape(3, 3)
            offset = np.linalg.norm((mat.T @ (w['qpos'][-1][-7:-4] - w['basket_xyz'][-1]))[:2])
            self.max_offset = max(self.max_offset, float(offset))
            if support and offset < .0005:
                self.press_ms += 1
        parked = 'withdrawn' in self.events and w['park_n'][-1] > .5 and right < .1 and support
        self.park_ms = self.park_ms+1 if parked else 0
        reward = 0.
        for name, ok in (('pickup', c.picked), ('fork', c.picked and w['fork_pads_n'][-1].min() > .05),
                         ('dose', c.dose == 1.), ('return', c.returned), ('landing', c.returned and support),
                         ('carry', support and height > .09 and right > .5),
                         ('press', 'carry' in self.events and self.press_ms > 250 and 50 < self.peak < 115),
                         ('withdrawn', 'press' in self.events and height > .06 and tamp < .1),
                         ('park', self.park_ms >= 500)):
            if ok and name not in self.events:
                self.events.add(name)
                reward += 2.
        return reward

    def _reward(self, previous: np.ndarray, events: float, dose_change: float):
        c, ref = self.cell, self.reference
        k = min(self.tick, ref.length-1)
        error = self.data.qpos[self.ctrl_pos] - ref.qpos[k, self.ctrl_pos]
        err2 = float(np.mean((error/.03)**2))
        energy = np.mean(np.abs(c.data.actuator_force[CTRL]*c.data.qvel[self.ctrl_vel]))
        track = float(np.exp(-err2 - .02*energy))
        hand = 0.
        task = 0.
        if self.failure:
            reward = -8.
        else:
            hand = sum(opposition(c.model, c.data, tips, surface)
                       for tips, surface in zip(self.tips, self.surfaces, strict=True)) / 2
            w = c.trace
            grip = min(1., float(w['grip_n'][-1].min()) / 2.)
            task = .2*grip + 8*dose_change + events
            if c.coffee_fault:
                task = -1.
            if 'landing' in self.events and w['base_n'][-1] <= .5:
                task -= 1.
            if c.returned and grip and w['base_n'][-1] > .5:
                force = w['tool_forces'][-1][2, 2]
                if force > .5:
                    task += float(np.exp(-((force-55.)/20.)**2 - (self.max_offset/.0005)**2))
                    if force >= 115.:
                        task -= 2.
            reward = task + .12*track + .04*hand - .01*np.mean((self.last_action-previous)**2)
            if self.report is not None:
                reward += 15. if self.report['physical'] else -8.
        return float(reward), dict(r_track=track, r_task=float(task), r_hand=hand, err2=err2)

    def _goal(self, c: HybridCell, tick: int, offset: np.ndarray) -> np.ndarray:
        c.tick = tick
        c.offset[CTRL] = self.scale[CTRL] * offset
        goal = self.initial.copy()
        desired = self.reference.nominal[tick] + c.offset
        goal[c.pos] = np.clip(c.prev + np.clip(desired-c.prev, -self.cfg.slew, self.cfg.slew), self.lo, self.hi)
        return goal

    def preview(self, action: np.ndarray) -> np.ndarray:
        """First 1 ms PD target for a candidate residual, without stepping the student."""
        if self.done:
            raise RuntimeError('No label for a terminated rollout')
        c = copy(self.cell)
        c.data = copy(self.data)
        c.offset, c.center, c.alignment = c.offset.copy(), c.center.copy(), c.alignment.copy()
        offset = self.last_action + (action-self.last_action)/self.cfg.control_steps
        desired = self._goal(c, self.tick, offset)[c.pos]
        c.physics.begin(self.model, c.data)
        return np.clip(c.command(desired, (desired-c.prev)/c.dt), self.lo, self.hi)

    def step(self, action: np.ndarray):
        if self.done:
            raise RuntimeError('Reset the terminated expert environment')
        a = np.asarray(action, dtype=float)
        if a.shape != (len(CTRL),) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.:
            raise ValueError('Expected 29 finite actions in [-1, 1]')
        c, ref, d = self.cell, self.reference, self.data
        previous, self.last_action = self.last_action, a.copy()
        start = self.tick
        dose = c.powder.h.sum()/c.powder.capacity if c.hybrid_coffee else c.dose
        stop = min(self.tick+self.cfg.control_steps, self.end_tick)
        events = 0.
        for t in range(start, stop):
            alpha = (t-start+1)/self.cfg.control_steps
            goal = self._goal(c, t, previous + alpha*(a-previous))
            d.xfrc_applied.fill(0.)
            for begin, end, body, force in self.pushes:
                if begin <= t < end:
                    d.xfrc_applied[body, :3] += force
            try:
                reason = c.step(goal)
                self.tick = t+1
                if reason:
                    self.failure = str(reason)
                    break
                events += self._event_reward()
            except (CycleError, ValueError, FloatingPointError) as exc:
                self.failure = str(exc)
                self.tick = t+1
                break
            if np.max(np.abs(d.qpos[self.ctrl_pos]-ref.qpos[t,self.ctrl_pos])) > self.cfg.max_deviation:
                self.failure = 'Deviation limit'
                break
        self.done = bool(self.failure or self.tick >= self.end_tick)
        terminal = bool(self.failure or self.tick >= ref.length)
        if self.start_tick == 0 and terminal:
            self.report = evaluate(c, self.failure)
        captured = c.powder.h.sum()/c.powder.capacity if c.hybrid_coffee else c.dose
        reward, info = self._reward(previous, events, captured-dose)
        info.update(tick=self.tick, failure=self.failure, terminal=terminal, substeps=self.tick-start)
        return *self.observe(), reward, self.done, info
