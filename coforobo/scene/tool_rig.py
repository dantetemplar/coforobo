"""Short physical grasp training. The wrist rides a 3-axis slide; the tool is always free."""


from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from mujoco import rollout
from scipy.spatial.transform import Rotation

from coforobo.paths import ROOT
from coforobo.physics import Worlds, backend
from coforobo.scene import tool_geometry
from coforobo.scene.pickup import SCENE
from coforobo.scene.pickup_motion import OPEN
from coforobo.scene.tools import portafilter, tamper

# Actions are a wrist offset in mm and seven finger motor targets in radians.
# Open fingers are an initial condition, not an angle reward or a closed pose.
RIGHT_OPEN = [0, .28, 0, 1.30, .06, 1.30, .06]


def rotation(side: str) -> Rotation:
    if side == 'right':
        return Rotation.from_euler('ZXZ', [35, -90, 12], degrees=True)
    return Rotation.from_euler('ZXY', [45, 107, -90], degrees=True)


def rig(side: str) -> mj.MjModel:
    if side not in ('left', 'right'):
        raise ValueError('Unknown hand')
    src = ET.parse(SCENE)
    root = ET.Element('mujoco')
    ET.SubElement(root, 'compiler', angle='radian', meshdir=str(ROOT/'data'))
    default = src.find('default')
    option = src.find('option')
    if default is None or option is None:
        raise ValueError('Missing source model options')
    root.extend([default, option])
    assets = ET.SubElement(root, 'asset')
    assets.extend(src.findall('.//asset/material'))
    assets.extend(g for g in src.findall('.//asset/mesh') if f'{side}_hand_' in g.get('file', ''))
    world = ET.SubElement(root, 'worldbody')
    mat = src.find('.//geom[@name="mat"]')
    if mat is None:
        raise ValueError('Missing mat geom')
    world.append(mat)
    carriage = ET.SubElement(world, 'body', name='slide')
    ET.SubElement(carriage, 'inertial', pos='0 0 0', mass='1', diaginertia='.01 .01 .01')
    actuator = ET.SubElement(root, 'actuator')
    for key, axis in zip('xyz', np.eye(3, dtype=int)):
        ET.SubElement(carriage, 'joint', type='slide', name=key, axis=' '.join(map(str, axis)), frictionloss='0')
        ET.SubElement(actuator, 'position', joint=key, kp='45000', kv='500')
    palm = src.find(f'.//body[@name="{side}_hand_mount"]')
    if palm is None:
        raise ValueError('Missing hand mount')
    palm.set('pos', '0 0 0')
    palm.set('quat', ' '.join(map(str, np.roll(rotation(side).as_quat(), 1))))
    carriage.append(palm)
    actuator.extend(g for g in src.findall('.//actuator/position') if g.get('name', '').startswith(side+'_hand_'))
    if side == 'left':
        basket = src.find('.//body[@name="basket"]')
        if basket is None:
            raise ValueError('Missing basket body')
        world.append(basket)
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
    if side == 'left':
        portafilter.install(spec, with_tamper=False)
        tool = 'basket'
    else:
        tamper.add_to_scene(spec)
        tool = 'tamper'
        knob = spec.geom('tamper_knob')
        knob.priority, knob.condim = 2, 6
        knob.friction[:] = [1.2, .006, .001]
        knob.solref[:] = [.004, 1]
        knob.solimp[:] = [.95, .99, .0002, .5, 2]
    tool_geometry.install(spec, sides=(side,))
    for b in palm.iter('body'):
        name = b.get('name')
        if name is None:
            raise ValueError('Body without name')
        spec.add_sensor(name=name, type=mj.mjtSensor.mjSENS_CONTACT,
                        objtype=mj.mjtObj.mjOBJ_BODY, objname=name,
                        reftype=mj.mjtObj.mjOBJ_BODY, refname=tool, intprm=[2, 3, 1])
    m = spec.compile()
    if m.neq or m.nq != 17 or m.nu != 10 or m.opt.timestep != .001:
        raise ValueError('Invalid free-tool rig')
    return m


def smooth(t: np.ndarray) -> np.ndarray:
    u = np.clip(t, 0., 1.)
    return u*u*(3-2*u)


class Trials:
    def __init__(self, side: str, workers: int=5) -> None:
        self.side = side
        self.model = m = rig(side)
        self.engine = backend()
        self.worlds: Worlds | None = None
        self.threads = [mj.MjData(m) for _ in range(workers)] if self.engine == 'native' else []
        self.open = np.array(OPEN if side == 'left' else RIGHT_OPEN)
        self.xyz = np.array([.38, .05, 1.065] if side == 'left' else [.425, -.075, 1.039])
        self.t = t = np.arange(1150)
        self.z = .034*(1-smooth(t/190))+.10*smooth((t-510)/420)
        self.dx = .032*smooth((t-710)/360)
        self.blend = smooth((t-210)/270)
        self.mass = m.body_mass[1:-1].sum()

    def runs(self, actions: np.ndarray, *, shift: np.ndarray | None = None,
             force: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, t = self.model, self.t
        actions = np.atleast_2d(actions)
        n = len(actions)
        q = np.tile(m.qpos0, (n, 1))
        q[:, 3:10] = self.open
        q[:, 10:13] = self.xyz
        if shift is not None:
            q[:, 10:12] += np.asarray(shift)*.001
        offset = actions[:, :3]*.001
        if self.side == 'left':
            tcp = self.xyz + [-.12/np.sqrt(2), -.12/np.sqrt(2), .008]
        else:
            tcp = self.xyz + [0., 0., .065]
        q[:, :3] = tcp-rotation(self.side).apply(offset)
        commands = np.zeros((n, len(t), 10))
        commands[:, :, :3] = q[:, None, :3]
        commands[:, :, 2] += self.z
        commands[:, :, 0] += self.dx
        q[:, :3] = commands[:, 0, :3]
        commands[:, :, 3:] = self.open + (actions[:, None, 3:]-self.open)*self.blend[None, :, None]
        commands += np.gradient(commands, axis=1)*(-1000*m.actuator_biasprm[:, 2]/m.actuator_gainprm[:, 0])
        commands[:, :, 2] += self.mass*9.81/m.actuator_gainprm[2, 0]
        np.clip(commands[:, :, 3:], *m.actuator_ctrlrange[3:].T, out=commands[:, :, 3:])
        state = np.zeros((n, mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS)))
        state[:, 1:18] = q
        spec = int(mj.mjtState.mjSTATE_CTRL)
        if force is not None:
            extra = np.zeros((n, len(t), m.nbody*6))
            values = np.asarray(force)
            if values.shape[-1] == 6:
                extra[:, 960:1030, -6:] = np.broadcast_to(values, (n, 6))[:, None, :]
            else:
                extra[:, 960:1030, -6:-3] = np.broadcast_to(values, (n, 3))[:, None, :]
            commands = np.concatenate((commands, extra), axis=-1)
            spec |= int(mj.mjtState.mjSTATE_XFRC_APPLIED)
        if self.engine == 'mjlab':
            if self.worlds is None or self.worlds.sim.num_envs != n:
                self.worlds = Worlds(m, n)
            states, sensors = self.worlds.rollout(state, commands)
        else:
            states, sensors = rollout.rollout(m, self.threads, state, commands, control_spec=spec)
        xyz = states[:, :, 11:14]-q[:, None, 10:13]
        tilt = 2*np.arcsin(np.linalg.norm(states[:, :, 15:17], axis=2).clip(0, 1))
        loads = np.linalg.norm(sensors.reshape(n, len(t), -1, 3), axis=3)
        return xyz*1000, np.rad2deg(tilt), loads
