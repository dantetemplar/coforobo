"""Robot-only motion primitives. No object pose, trajectory library or pickup policy."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.policy.pickup_bc import park
from coforobo.scene.motion import ik, smooth_path
from coforobo.scene.pickup_motion import FINGERS, OPEN, PINCH, TOUCH, arm_bounds, arm_ids, home_pose

# Centre between the finger pads in the left hand mount frame (m).
TCP = np.array([.094, -.074, 0.])
LINK = 'left_hand_mount'


def contact_n(touch):
    return np.array([v.sum() for v in np.split(touch[0], [7, 14, 21])])


class Hand:
    def __init__(self, model):
        self.model = model  # robot only, not the world
        self.data = mj.MjData(model)
        self.pitch = model.joint('head_pitch_joint').qposadr.item()
        self.fingers = [model.joint(f'left_hand_{n}_joint').qposadr.item() for n in FINGERS]
        self.target = park(model)
        self.target[self.pitch] = .82
        self.tcp, self.rotation = self.fk(self.target)

    def fk(self, q):
        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        hand = self.data.body(LINK)
        rot = hand.xmat.reshape(3, 3).copy()
        return hand.xpos + rot @ TCP, rot

    def plan(self, kind, ms, values):
        """Return 1 kHz setpoints. Relative moves follow a straight Cartesian path."""
        n = {'hold': 0, 'look': 1, 'fingers': 1, 'joints': 7, 'move': 4, 'shift': 3}[kind]
        a = np.asarray(values, dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all() or not 1 <= ms <= 4000:
            raise ValueError(f'{kind}: expected {n} finite numbers and duration 1..4000 ms')
        q = self.target.copy()
        poses = [q]
        if kind == 'hold':
            return np.tile(q, (ms, 1))
        if kind in ('move', 'shift'):
            if kind == 'move':
                # Absolute pose in the calibrated station frame; generic overhand orientation.
                rot = Rotation.from_euler('ZXY', [a[3], 107, -90], degrees=True).as_matrix()
                path = [a[:3]*.001]
                seed = home_pose(self.model)
            else:
                rot = self.rotation
                length = np.linalg.norm(a)
                if length > 200:
                    raise ValueError('Relative motion limited to 200 mm')
                path = self.tcp + np.linspace(0, 1, max(1, int(np.ceil(length/5)))+1)[1:, None]*a*.001
                seed = q
            joints = arm_ids(self.model)
            for xyz in path:
                solved = ik(self.model, seed, 'left', LINK, xyz - rot @ TCP, rot,
                            bounds=arm_bounds(self.model, 'left'), orientation_weight=.06, seed_weight=.001)
                # Keep the current hand, head and body configuration even when reseeding IK.
                seed = q.copy()
                seed[joints] = solved[joints]
                poses.append(seed)
        else:
            end = q.copy()
            if kind == 'look':
                end[self.pitch] = np.deg2rad(a[0])
            elif kind == 'joints':
                end[self.fingers] = a
            else:
                if not 0 <= a[0] <= 1:
                    raise ValueError('Closure must be between 0 and 1')
                end[self.fingers] = [np.interp(a[0], [0, .75, 1], angles)
                                     for angles in zip(OPEN, TOUCH, PINCH)]
            poses.append(end)
        block = smooth_path(poses)(np.arange(1, ms+1)/ms)
        limits = self.model.jnt_range[1:]
        if np.any(block[:, 7:] < limits[:, 0]-1e-8) or np.any(block[:, 7:] > limits[:, 1]+1e-8):
            raise ValueError('Joint limit exceeded')
        if np.max(abs(np.diff(block, axis=0, prepend=q[None]))) > .004:
            raise ValueError('Too fast (>4 rad/s); increase duration_ms')
        return block
