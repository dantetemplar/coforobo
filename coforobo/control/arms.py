"""Robot-only FK of the two hand mounts for the kinematic teacher labels."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from coforobo.control.proprio import actuator_map
from coforobo.paths import OUT


class Arms:
    def __init__(self) -> None:
        self.model = m = mj.MjModel.from_xml_path(str(OUT / 'wbc_pickup_h2.xml'))
        if m.nq != 52 or m.nu != 45:
            raise ValueError('Expected bare H2')
        self.data = mj.MjData(m)
        self.address = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.order = actuator_map(m)
        self.links = [m.body(side+'_hand_mount').id for side in ('left', 'right')]

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        d.qpos[self.address] = q[self.order]
        mj.mj_kinematics(self.model, d)
        return d.xpos[self.links]*1000, d.xmat[self.links].reshape(2, 3, 3)


def relative(points: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    left = rotations[..., 0, :, :].swapaxes(-2, -1)
    displacement = (left @ (points[..., 1, :]-points[..., 0, :])[..., None])[..., 0]
    attitude = left @ rotations[..., 1, :, :]
    return np.concatenate([displacement, 100*attitude.reshape(*displacement.shape[:-1], 9)], axis=-1)
