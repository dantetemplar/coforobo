"""Physical student and DAgger. The oracle is only invoked on separate roll-ins."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from coforobo_h2 import drives
from coforobo_h2.proprio import SensorBus

from coforobo.audit.bare_score import evaluate
from coforobo.control.dex3 import Dex3Skin
from coforobo.dataset import CHANNELS, distort
from coforobo.env.bare import BareStation
from coforobo.expert.env import EnvConfig, ExpertEnv, HybridCell
from coforobo.expert.policy import ExpertPolicy
from coforobo.perception import stereo_rgbd as stereo
from coforobo.policy.pickup_bc import park
from coforobo.policy.visual_student import JOINTS, MEMORY
from coforobo.scene.grind import CycleError
from experiments.probes.bare_student import _encode_rgb, _las2_depth_batch, decode_rgb
from experiments.student.fit import load_student
from experiments.student.vision import encode


class StudentCell(HybridCell):
    """Position PD with robot bias and velocity compensation, no teacher state."""
    def _init_feedback(self, model):
        self.bus = SensorBus(model)
        self.skin = Dex3Skin(model)
        self.packets = deque(maxlen=128)
        self.commands = []

    def _latch_feedback(self):
        self.bus.latch(self.data.sensordata, self.skin.sample(self.data))

    def command(self, desired, speed):
        self.packets.append(self.bus.read(self.data.sensordata))
        self.commands.append(desired.copy())
        return desired + (self.data.qfrc_bias[self.vel] + self.kv*speed)/self.kp


class DriveCell(StudentCell):
    """Optional 1 kHz joint-space stiffness reflex from the robot's own encoders.

    Extra torque = stiff*kp*(goal-q) - damp*dq on the right arm, delivered as a
    position offset through the same official servo and force limits. Uses the
    sensor packet only (no simulator state, no object information)."""
    trim: np.ndarray
    stiff_log: list
    task_log: list
    anchor: np.ndarray | None = None
    stiff = 0.
    damp = 0.
    reflex = slice(31,38)

    task=None

    def command(self,desired,speed):
        ctrl=super().command(desired,speed)+self.trim
        if self.task is not None:
            # 1 kHz hold of the lateral right-in-left wrist position between
            # 10 Hz decisions (relative to the anchor sampled at the decision).
            from coforobo_h2.proprio import actuator_map
            if not hasattr(self,'sdk'):
                self.sdk=actuator_map(self.model)
            packet=self.packets[-1]
            q,dq=packet.q[self.sdk],packet.dq[self.sdk]
            jl,jr,proj,k,damp=self.task
            left,right=slice(17,24),slice(31,38)
            if self.anchor is None:
                self.anchor=q.copy()
            e=proj@(jl@(q[left]-self.anchor[left])+jr@(q[right]-self.anchor[right]))
            v=proj@(jl@dq[left]+jr@dq[right])
            force=-k*e-damp*v  # N, with e in mm and v in mm/s
            ctrl[right]+=(jr.T@force)/1000./self.kp[right]
        if self.stiff:
            from coforobo_h2.proprio import actuator_map
            if not hasattr(self,'sdk'):
                self.sdk=actuator_map(self.model)
            packet=self.packets[-1]
            q,dq=packet.q[self.sdk][self.reflex],packet.dq[self.sdk][self.reflex]
            r=self.reflex
            torque=self.stiff*self.kp[r]*(desired[r]-q)-self.damp*dq
            ctrl[r]+=torque/self.kp[r]
        return ctrl


def history(cell, rng):
    packets = list(cell.packets)
    t = len(packets)-cell.domain.lag_ms
    indices = np.maximum(0,t-10*np.arange(9,-1,-1))
    values = {k:np.stack([getattr(packets[i],k) for i in indices]).astype('f') for k in CHANNELS}
    distort(values,cell.domain.noise,rng)
    return torch.from_numpy(np.r_[np.column_stack([values[k].reshape(10,-1) for k in CHANNELS]).ravel(),
                                  cell.prev.astype('f')])


def capture(cell, eyes, las, tick, *, dense=False):
    g = eyes.g
    left,right = eyes.pair(cell.data.qpos,cell.powder.surface(),cell.dose,tick,cell.domain.noise,
                           np.random.default_rng([cell.domain.seed,4242,tick]), cell.powder.particles())
    disp, valid = _las2_depth_batch(las,left[None],right[None],g)
    disp = disp[:,:,g.margin:]
    valid = valid[:,:,g.margin:] & (disp > 0)
    mm = np.zeros_like(disp,dtype=np.uint16)
    mm[valid] = np.clip(np.rint(stereo.FOCAL*stereo.BASELINE*1000/disp[valid]),1,65535).astype(np.uint16)
    rgb = decode_rgb(_encode_rgb(left[:,g.margin:]))
    return encode(rgb[None],mm,g.describe(),dense=dense)[0]


def interpolate(previous,delta,limits):
    if delta.shape != (15,29) or not np.isfinite(delta).all():
        raise ValueError('Bad motor chunk')
    knots = np.tile(previous,(6,1))
    knots[1:,JOINTS] += delta[:5]
    knots = np.clip(knots,*limits)
    goals = []
    prev = previous
    for a,b in zip(knots[:-1],knots[1:],strict=True):
        for u in range(1,21):
            prev = prev + np.clip(a+(b-a)*u/20-prev,-.0039,.0039)
            goals.append(prev)
    return goals


def drive_commands(previous,trim,chunk,limits):
    """Use only the first 100 ms. Never reset a saturated joint to a teacher target."""
    if chunk.shape!=(15,90) or not np.isfinite(chunk).all():
        raise ValueError('Expected finite 15 x (45 position + 45 trim) predictions')
    goals=(previous+chunk[:5,:45]).clip(*limits)
    trims=chunk[:5,45:].clip(-.12,.12)
    prev=previous
    for goal,end in zip(goals,trims,strict=True):
        start=prev
        for k in range(1,21):
            prev=prev+np.clip(start+(goal-start)*(k/20)-prev,-.0039,.0039)
            yield prev,trim+(end-trim)*(k/20)
        trim=end


@torch.inference_mode()
def rollout(domain, checkpoint: Path, save: Path | None = None, limit=61000, *, aligned=False, scene=False,
            dense=False):
    from experiments.probes.modal_apps.bare_student import load_las2
    torch.set_num_threads(1)
    if dense:
        if scene:
            raise ValueError('Select one policy')
        from coforobo.policy.dense_student import load_dense
        model = load_dense(checkpoint)
        aligned = True
    elif scene:
        from coforobo.policy.scene_student import load_scene
        model = load_scene(checkpoint)
        aligned = True
    elif aligned:
        from experiments.student.drive_fit import load_model
        model = load_model(checkpoint)
    else:
        model = load_student(checkpoint)
    stream = model.stream() if dense else None
    cfg = BareStation.from_record(domain)
    m, bed = cfg.build(fixed=True)
    drives.apply(m)
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = DriveCell(cfg,m,bed,initial) if aligned else StudentCell(cfg,m,bed,initial)
    las = load_las2()
    eyes = stereo.Eyes(m)
    frames, sensors, states, rates, ticks = [],[],[],[],[]
    rng = np.random.default_rng([cfg.seed,312])
    trim=np.zeros(45)
    pending = deque([(c.prev.copy(),trim) for _ in range(cfg.rgb_lag_ms)])
    goal = initial.copy()
    failure = None
    try:
        for t in range(limit):
            if t%100 == 0:
                frame = capture(c,eyes,las,t,dense=dense)
            if not pending:
                sensed = history(c,rng)
                ticks.append(t)
                if save or stream is None:
                    frames.append(frame)
                    sensors.append(sensed)
                if save:
                    states.append(c.data.qpos.copy())
                    rates.append(c.data.qvel.copy())
                if stream is not None:
                    # No window reconstruction or repeated host-to-device copies.
                    output = stream.step(frame[None].cuda(),sensed[None].cuda())
                else:
                    v,s = window(torch.stack(frames[-MEMORY:]),torch.stack(sensors[-MEMORY:]),-1)
                    inputs = (v[None].cuda(),s[None].cuda())
                    output = model(*inputs,frames[0][None].cuda()) if scene else model(*inputs)
                delta = output[0].cpu().numpy()
                if aligned:
                    pending.extend(drive_commands(c.prev,trim,delta,m.actuator_ctrlrange.T))
                else:
                    pending.extend((p,trim) for p in interpolate(c.prev,delta,m.actuator_ctrlrange.T))
            target,trim = pending.popleft()
            goal[c.pos] = target
            if isinstance(c,DriveCell):
                c.trim=trim
            try:
                failure = c.step(goal)
            except (CycleError,ValueError,FloatingPointError) as exc:
                failure = str(exc)
            if failure:
                break
    finally:
        eyes.close()
    audit = evaluate(c,str(failure) if failure else None)
    if save and frames:
        with save.open('xb') as f:
            torch.save(dict(vision=torch.stack(frames), sensors=torch.stack(sensors), ticks=ticks,
                            q=torch.tensor(np.array(states)),dq=torch.tensor(np.array(rates)),
                            commands=torch.tensor(np.array(c.commands)), ctrl=torch.tensor(np.array(c.trace['ctrl']))),f)
    return dict(seed=cfg.seed, decisions=len(ticks), elapsed_ms=t+1, failure=audit.get('failure'),
                physical=bool(audit['physical']), audit=audit, picked=bool(c.picked), dose=c.dose,
                returned=bool(c.returned), lift_mm=float((c.data.qpos[-12]-c.floor_z)*1000),
                max_lift_mm=max([0.]+[float(1000*(q[-12]-c.floor_z)) for q in c.trace['qpos']]))


def window(vision,sensors,i):
    if i == -1:
        i = len(vision)-1
    idx = (i+torch.arange(1-MEMORY,1)).clamp_min(0)
    return vision[idx], sensors[idx]


class RecoveryCell(HybridCell):
    recorded: np.ndarray | None = None
    inverse_target: np.ndarray
    targets: list

    def command(self, desired,speed):
        if self.recorded is not None:
            return self.recorded[len(self.trace['ctrl'])]
        ctrl = super().command(desired,speed).clip(*self.model.actuator_ctrlrange.T)
        # Invert the *student* velocity and gravity compensation. The actual
        # teacher torque/position command cannot be fed back as a nominal target.
        ratio = self.kv / (self.kp*self.dt)
        req = (ctrl-self.data.qfrc_bias[self.vel]/self.kp + ratio*self.inverse_target)/(1.+ratio)
        self.inverse_target = self.inverse_target + np.clip(req-self.inverse_target,-.0039,.0039)
        self.inverse_target = self.inverse_target.clip(*self.model.actuator_ctrlrange.T)
        self.targets.append(self.inverse_target.copy())
        return ctrl


class RecoveryEnv(ExpertEnv):
    cell_type = RecoveryCell


def correction(ref, record, index, expert='/expert.pt'):
    torch.set_num_threads(1)
    policy = ExpertPolicy(expert)
    env = RecoveryEnv(ref,EnvConfig(**policy.meta['env']))
    env.reset()
    cell = env.cell
    assert isinstance(cell,RecoveryCell)
    t = record['ticks'][index]
    goal = env.initial.copy()
    cell.recorded = record['ctrl'].numpy()
    for cmd in record['commands'][:t].numpy():
        goal[cell.pos] = cmd
        if error := cell.step(goal):
            raise ValueError(f'Prefix divergence: {error}')
    for field, measured in [('q',cell.data.qpos),('dq',cell.data.qvel)]:
        np.testing.assert_array_equal(measured,record[field][index].numpy())
    env.tick = t
    cell.recorded = None
    cell.inverse_target = cell.prev.copy()
    cell.targets = []
    while not env.done:
        env.step(policy.act(*env.observe()))
    audit = env.report or {}
    result = dict(tick=t, stop=env.tick, physical=bool(audit.get('physical')),failure=audit.get('failure'))
    if not result['physical'] or len(cell.targets) < 300:
        return result,None
    v,s = window(record['vision'],record['sensors'],index)
    desired = torch.tensor(np.asarray(cell.targets)[19:300:20],dtype=torch.float32)
    return result, dict(vision=v,sensors=s,delta=(desired-s[-1,-45:])[:,JOINTS],valid=torch.ones(15,dtype=torch.bool))
