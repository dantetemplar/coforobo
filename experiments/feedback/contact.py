"""Short physical branches of the WBC task, integrated by native MuJoCo, NOT Warp.

Only training/diagnostic resets read scene state. Each branch starts from one
recorded pre-contact pose. Initial velocity is estimated from earlier samples.
Use logged nominal actions to isolate wrist control, not as a deployment policy.
"""
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from coforobo_h2 import model as h2_model

from coforobo.night.audit_warp import conditions
from coforobo.world.h2_servo import Servo
from coforobo.world.wrist_observer import NIGHT, TRAIN
from experiments.common.policy import ROOT, WristPolicy

# 11.6 to 13.6 seconds in the archive; labels used by the environment only.
FIRST, LAST = 580, 680
CHANNELS = ('fork', 'thumb', 'middle', 'index')


def compile_task():
    from coforobo_wbc import PICK_TASK
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg
    cfg = load_env_cfg(PICK_TASK, play=True)
    model = Scene(cfg.scene, device='cpu').spec.compile()
    cfg.sim.mujoco.apply(model)
    if (model.nq, model.nv, model.nu, model.neq, model.opt.timestep, cfg.decimation) != (60, 58, 45, 0, .001, 20):
        raise ValueError('Expected free H2 pickup task at 1 kHz')
    np.testing.assert_array_equal(model.jnt_qposadr[model.actuator_trnid[:, 0]], np.arange(7, 52))
    return model


@dataclass
class Branch:
    pose: np.ndarray
    velocity: np.ndarray
    commands: np.ndarray
    offset: np.ndarray

    @classmethod
    def load(cls, path, model):
        with np.load(path, allow_pickle=False) as data:
            if float(data['dt']) != .02 or len(data['actions']) < LAST:
                raise ValueError('Expected full WBC archive at 50 Hz')
            before, pose = data['qpos_before'][FIRST-1:FIRST+1].astype(float)
            commands = data['actions'][FIRST-1:LAST].astype(float)
            offset = conditions(data)[3:].copy()
        velocity = np.empty(model.nv)
        mj.mj_normalizeQuat(model, pose)
        mj.mj_normalizeQuat(model, before)
        mj.mj_differentiatePos(model, velocity, .02, before, pose)
        return cls(pose, velocity, commands, offset)


def score(force, grip, seated, relief):
    """Reward is not the referee: penalize overload AND missed support/grip."""
    peak = float(force.max())
    loss = float(np.mean(~seated[-60:]))
    lost_grip = bool((grip <= .5).any())
    # Holding the basket above the fork would otherwise be an easy solution.
    cost = (peak + 3.*max(0., peak-11.) + 2.*float(np.maximum(force-10., 0.).mean())
            + 100.*lost_grip + 50.*loss + 30.*float(loss > 0) + .1*float(relief.mean()))
    return dict(reward=-cost, peak_N=peak, min_grip_N=float(grip.min()),
                unsupported_ms=int(np.count_nonzero(~seated[-60:])*20),
                above_ms=int(np.count_nonzero(force > 12)*20), max_mm=float(relief.max()),
                valid_contact=bool(not lost_grip and loss == 0 and peak <= 12.))


class Bench:
    def __init__(self, model, paths=None):
        self.model = model
        self.robot = h2_model.load(ROOT / 'out/wbc_pickup_h2.xml')
        self.origin = model.body('station/grinder').pos.copy()
        self.tracks = [Branch.load(p, model) for p in (paths or [NIGHT / p for p in TRAIN])]
        sensors = [model.sensor(i) for i in range(model.nsensor)]
        self.addresses = []
        for channel in CHANNELS:
            sensor, = [s for s in sensors if s.name.startswith(channel+'_load_') and s.name.endswith('_force')]
            self.addresses.append(slice(sensor.adr.item(), sensor.adr.item()+3))

    def run(self, gains, track, height_mm=0.):
        m, branch = self.model, self.tracks[track]
        # Only the fixed grinder moves between resets. No passive state writes after reset.
        m.body('station/grinder').pos[:] = self.origin + np.r_[branch.offset, height_mm*.001]
        d = mj.MjData(m)
        d.qpos[:] = branch.pose
        d.qvel[:] = branch.velocity
        servo = Servo(self.robot, relief_mm=gains.cap_mm, observer=WristPolicy(gains))
        n = len(branch.commands)-1
        loads = np.empty((n, 20, 4, 3))
        pose_ok = np.zeros(n, bool)
        relief = np.empty(n)
        chute = d.site('station/dose_target')
        xyz = d.qpos[53:56]
        sensors = [d.sensordata[s] for s in self.addresses]
        for k, (a, b) in enumerate(zip(branch.commands[:-1], branch.commands[1:], strict=True)):
            speed = (b-a)/.02
            for i, desired in enumerate(np.linspace(a, b, 21)[1:]):
                mj.mj_step1(m, d)
                ctrl = servo.command(desired, speed, d.qpos[:52], d.qvel[:51], d.qfrc_bias[:51])
                d.ctrl[:] = np.clip(ctrl, *m.actuator_ctrlrange.T)
                mj.mj_step2(m, d)
                loads[k, i] = sensors
            pose_ok[k] = (np.linalg.norm(xyz-chute.xpos) < .006 and 1-2*(d.qpos[57:59]**2).sum() > .99863)
            relief[k] = servo.relief*1000
        if d.warning.number.any() or not np.isfinite(loads).all() or abs(d.time-n*.02) > 1e-6:
            raise RuntimeError('Invalid physics branch')
        net = np.linalg.norm(loads.mean(axis=1), axis=-1)
        force, grip = net[:, 0], net[:, 1:].min(axis=1)
        seated = pose_ok & (force > .25) & (grip > .5)
        return score(force, grip, seated, relief)
