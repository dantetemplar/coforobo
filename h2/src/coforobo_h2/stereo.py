"""H2 head stereo: fixed camera capture and pinhole geometry (numpy only)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import mujoco as mj
import numpy as np

from . import params

EYES = params.CAMERA_NAMES
# Common virtual pinhole after rectification. Approximate, not factory calibration.
ROWS, COLS = params.CAMERA_ROWS, params.CAMERA_COLS
FOCAL = params.CAMERA_FOCAL
PRINCIPAL = np.array([(COLS - 1) / 2, (ROWS - 1) / 2])


@dataclass(frozen=True)
class StereoPair:
    rgb: np.ndarray       # (2, H, W, 3), left first
    origins: np.ndarray   # (2, 3), metres in the calibrated station frame
    rotations: np.ndarray # (2, 3, 3), optical axes (right, down, forward) in world


class RendererLike(Protocol):
    def update_scene(self, data: mj.MjData, *, camera: str) -> None: ...
    def render(self) -> np.ndarray: ...


def capture(renderer: RendererLike, data: mj.MjData) -> StereoPair:
    """Two fixed cameras, one physics instant. Head pose via forward kinematics."""
    images, origins, rotations = [], [], []
    for name in EYES:
        eye = data.camera(name)
        renderer.update_scene(data, camera=name)
        images.append(renderer.render())
        origins.append(eye.xpos.copy())
        rotations.append(eye.xmat.reshape(3, 3) * [1, -1, -1])
    return StereoPair(np.stack(images), np.stack(origins), np.stack(rotations))


def project(points: np.ndarray, origin: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    local = (points - origin) @ rotation
    return local[..., :2] * FOCAL / local[..., 2:] + PRINCIPAL


def on_plane(uv: np.ndarray, origin: np.ndarray, rotation: np.ndarray, z: float) -> np.ndarray:
    xy = (uv - PRINCIPAL) / FOCAL
    rays = np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1) @ rotation.T
    if np.any(rays[..., 2] >= -.1):
        raise ValueError("View is not directed at the worktop")
    return origin + rays * ((z - origin[2]) / rays[..., 2:])
