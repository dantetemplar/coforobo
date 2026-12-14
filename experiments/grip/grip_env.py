"""Short, floating H2 pickup environment. Only the referee has access to tool state."""
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.dex3 import Dex3Skin
from experiments.common.policy import OUT

SCENE = OUT.parent/'pickup.xml'
BEGIN, END, PERIOD = 4100, 7100, 100  # plant samples, not actor features
JOINTS = slice(21, 31)  # actuator order: wrist roll/pitch/yaw and seven left hand joints
LIMIT = np.array([.018, .014, .014, .05, .06, .065, .065, .09, .065, .09])
ALPHA = .35
U = np.arange(1, PERIOD+1)[:, None]/PERIOD
BLEND = U*U*(3.-2.*U)
TRAIN = tuple(f'demos/{i:02d}_clean' for i in range(4))
VALID = tuple(f'v3/dev/{i:02d}_clean' for i in range(2))
TEST = tuple(f'v3/test/{i:02d}_clean' for i in range(4))
BANK = OUT/'transformer_01'


@dataclass(frozen=True)
class Track:
    q: np.ndarray
    v: np.ndarray
    ctrl: np.ndarray
    station: np.ndarray

    @classmethod
    def load(cls, folder: Path):
        with np.load(folder/'world.npz', allow_pickle=False) as data:
            if (data['interrupted'] or 'disturbance' in data or 'hand_fault_ms' in data
                    or data['grip_n'][BEGIN].max() > .01 or data['mat_n'][BEGIN] < 1
                    or float(data['dt']) != .001):
                raise ValueError(f'Expected an unforced, pre-contact reset: {folder}')
            return cls(data['qpos'][BEGIN].copy(), data['qvel'][BEGIN].copy(),
                       data['ctrl'][BEGIN:END].copy(), data['grinder_xy'].copy())


@dataclass(frozen=True)
class Case:
    source: str
    xy_mm: tuple
    yaw_deg: float
    grams: float
    com_mm: tuple
    friction: float
    force_n: tuple
    impulse_ms: int
    duration_ms: int


def sample(seed, k, sources, *, push=True, nominal=False):
    rng = np.random.default_rng([seed, k])
    source = sources[k % len(sources)]
    if nominal:
        return Case(source, (0., 0.), 0., 380., (0., 0.), 1.8, (0., 0., 0.), 2450, 65)
    xy = tuple(rng.uniform(-2.2, 2.2, 2))
    yaw = rng.uniform(-1.6, 1.6)
    mass = rng.uniform(330., 440.)
    com = tuple(rng.uniform(-4., 4., 2))
    mu = rng.uniform(.8, 1.9)
    a = rng.uniform(0., 2*np.pi)
    f = rng.uniform(5., 13.) if push else 0.
    return Case(source, xy, yaw, mass, com, mu, (f*np.cos(a), f*np.sin(a), 0.),
                int(rng.integers(2410, 2500)), int(rng.integers(45, 80)))


def observation(target, q, dq, tau, touch, previous):
    """The entire input boundary: ten motor channels, tactile array and last action."""
    obs = np.r_[target, q, (q-target)*25, dq*.25, tau, np.sqrt(touch/5.), previous]
    if obs.shape != (93,) or not np.isfinite(obs).all():
        raise ValueError('Invalid gripper telemetry')
    return obs.clip(-5, 5).astype(np.float32)


def command_block(nominal, previous, latent):
    delta = ALPHA*(np.tanh(latent)-previous)
    return nominal+(previous+BLEND*delta)*LIMIT, previous+delta


def reward(height, tilt, airborne, pressure, slip, failed):
    """No target pose, contact identity, number of digits or preferred orientation of the hand."""
    lifted = np.clip(height/.115, 0., 1.)*airborne
    return float((lifted*(.2+.22*np.exp(-(tilt/3.)**2))
                  - .00005*pressure**2 - .025*np.minimum(slip, 10.)).sum()/PERIOD-5.*failed)


class GripEnv:
    def __init__(self, *, gain=1.):
        if not 0. < gain <= 1.:
            raise ValueError('Expected positive residual gain up to one')
        self.gain = gain
        self.m = m = mj.MjModel.from_xml_path(str(SCENE))
        self.d = mj.MjData(m)
        self.skin = Dex3Skin(m)
        self.tool = m.body('basket')
        self.inertia = self.tool.inertia.copy()
        self.com = self.tool.ipos.copy()
        self.station = m.body('grinder').pos.copy()
        self.tracks = {}
        ids = m.actuator_trnid[JOINTS, 0]
        self.qids, self.vids = m.jnt_qposadr[ids], m.jnt_dofadr[ids]
        self.handle = m.geom('handle').id
        self.palm = m.body('left_hand_mount').id
        if m.neq or m.nmocap or m.opt.timestep != .001 or not np.isclose(self.tool.mass[0], .38):
            raise ValueError('Wrong plant or non-free tool')
        # Symmetric collision whitelist: -1 unexpected, 0 foot, 1 mat, 2 hand/tool.
        self.kind = np.full((m.ngeom, m.ngeom), -1, np.int8)
        for i in range(m.ngeom):
            name = m.body(m.geom_bodyid[i]).name
            if name in ('left_ankle_pitch_link', 'right_ankle_pitch_link'):
                self.kind[i, m.geom_type == mj.mjtGeom.mjGEOM_PLANE] = 0
            if name.startswith('left_hand_'):
                for part in ('handle', 'stem', 'heel'):
                    self.kind[i, m.geom(part).id] = 2
        for part in ('basket_base', 'heel'):
            self.kind[m.geom('mat').id, m.geom(part).id] = 1
        self.kind = np.maximum(self.kind, self.kind.T)
        self.wrench = np.zeros(6)

    def reset(self, case):
        m, d = self.m, self.d
        if case.source not in self.tracks:
            self.tracks[case.source] = Track.load(BANK/case.source)
        track = self.tracks[case.source]
        self.tool.mass[0] = case.grams*.001
        self.tool.inertia[:] = self.inertia*(case.grams/380.)
        self.tool.ipos[:] = self.com+np.r_[case.com_mm, 0.]*.001
        m.geom_friction[self.handle, 0] = case.friction
        m.body('grinder').pos[:] = self.station+np.r_[track.station, 0.]
        mj.mj_setConst(m, d)
        mj.mj_resetData(m, d)
        d.qpos[:] = track.q
        d.qvel[:] = track.v
        j = m.joint('portafilter').qposadr.item()
        d.qpos[j:j+2] += np.array(case.xy_mm)*.001
        angle = np.deg2rad(case.yaw_deg)*.5
        quat = np.empty(4)
        mj.mju_mulQuat(quat, np.array([np.cos(angle), 0., 0., np.sin(angle)]), track.q[j+3:j+7])
        d.qpos[j+3:j+7] = quat
        self.z0 = d.qpos[j+2]
        self.case, self.track, self.offset = case, track, 0
        self.last = np.zeros(10)
        self.pressure = np.zeros(33)
        self.picked = False
        self.anchor = None
        self.failure = None
        self.trace = []
        d.ctrl[:] = track.ctrl[0]
        mj.mj_forward(m, d)
        if any(self.kind[a, b] == 2 for a, b in d.contact.geom):
            raise ValueError('Reset starts with hand contact')
        return self.observe()

    def observe(self):
        d = self.d
        return observation(self.track.ctrl[self.offset, JOINTS], d.qpos[self.qids], d.qvel[self.vids],
                           d.actuator_force[JOINTS], self.pressure, self.last)

    def step(self, latent, capture=False):
        m, d, k, case = self.m, self.d, self.offset, self.case
        nominal = self.track.ctrl[k:k+PERIOD]
        ctrl = nominal.copy()
        correction, self.last = command_block(np.zeros((PERIOD, 10)), self.last, latent)
        ctrl[:, JOINTS] += self.gain*correction
        np.clip(ctrl, *m.actuator_ctrlrange.T, out=ctrl)
        force = d.xfrc_applied[self.tool.id, :3]
        measures = []
        for j, command in enumerate(ctrl, k):
            if j == case.impulse_ms:
                force[:] = case.force_n
            elif j == case.impulse_ms+case.duration_ms:
                force[:] = 0.
            if capture:
                self.trace.append((d.qpos.copy(), command.copy(), force.copy()))
            d.ctrl[:] = command
            mj.mj_step(m, d)
            ids = d.contact.geom
            kinds = self.kind[ids[:, 0], ids[:, 1]]
            if kinds.min(initial=0) < 0:
                self.failure = 'collision'
            mat = normal = 0.
            for i in np.flatnonzero(kinds > 0):
                mj.mj_contactForce(m, d, i, self.wrench)
                if kinds[i] == 1:
                    mat += self.wrench[0]
                else:
                    normal += self.wrench[0]
            height = d.xpos[self.tool.id, 2]-self.z0
            tilt = np.degrees(np.arccos(np.clip(d.xmat[self.tool.id, 8], -1., 1.)))
            air = mat < .1 and normal > .1
            slip = 0.
            if height > .01 and self.anchor is None:
                self.anchor = d.xmat[self.palm].reshape(3, 3).T@(d.geom_xpos[self.handle]-d.xpos[self.palm])
            if self.anchor is not None:
                local = d.xmat[self.palm].reshape(3, 3).T@(d.geom_xpos[self.handle]-d.xpos[self.palm])
                slip = np.linalg.norm(local-self.anchor)*1000
            if self.picked and (not air or height < .095):
                self.failure = self.failure or 'lost'
            self.picked |= air and height > .110
            measures.append((height, tilt, air, normal, slip))
            if self.failure:
                break
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError('Unstable simulation')
        self.pressure = self.skin.sample(d)[0]
        self.offset += len(measures)
        metrics = np.array(measures)
        r = reward(*metrics.T, self.failure is not None)
        return (None if self.failure or self.offset >= END-BEGIN else self.observe()), r, metrics
