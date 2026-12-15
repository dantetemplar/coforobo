"""Fit a pose-conditioned approach/lift from physically verified H2 examples."""


from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc

from coforobo.config import CENTER, RANGE
from coforobo.paths import OUT
from coforobo.scene.grind import CycleError
from coforobo.scene.motion import smooth_path
from coforobo.scene.pickup import SCENE, PickupCycle
from coforobo.scene.pickup_motion import arm_ids, expert_approach, home_pose, pickup_plan

WEIGHTS = OUT / "pickup/pickup_bc.npz"


def poses(count: int, seed: int) -> np.ndarray:
    unit = qmc.LatinHypercube(d=3, seed=seed).random(count * 2)
    cases = CENTER + (2 * unit - 1) * RANGE
    # Keep the entire heel on the mat, not across the lip of the counter.
    tail = cases[:, :2] - .175 * np.column_stack((np.cos(np.radians(cases[:, 2])),
                                                  np.sin(np.radians(cases[:, 2]))))
    return cases[(tail[:, 0] > .233) & (tail[:, 1] > -.114)][:count]


def scenes(count: int, seed: int) -> np.ndarray:
    # Independent randomizations: the grinder is not predictable from the tool.
    offsets = (qmc.LatinHypercube(2, seed=seed+1).random(count) * 2 - 1) * .006
    return np.column_stack((poses(count, seed), offsets))


def place(model: mj.MjModel, pose: np.ndarray) -> None:
    """Set initial conditions only. No object state changes after reset."""
    x, y, angle = pose
    half = np.radians(angle - 45.) / 2
    idx = model.joint("portafilter").qposadr.item()
    model.qpos0[idx:idx+2] = [x, y]
    model.qpos0[idx+3:idx+7] = [np.cos(half), 0, 0, np.sin(half)]


def park(model: mj.MjModel) -> np.ndarray:
    # A single observation posture independent of the randomized holder.
    q = home_pose(model)
    q[arm_ids(model)] = [-.193, .86, -.763, -.102, 1.362, .045, -.45]
    return q


def approach_from_park(model: mj.MjModel,
                       paths: dict[str, Callable[[float | np.ndarray], np.ndarray]]) -> dict[str, Callable[[float | np.ndarray], np.ndarray]]:
    paths["align"] = smooth_path([park(model), paths["approach"](0.)])
    return paths


@lru_cache(maxsize=1)
def worker_model() -> mj.MjModel:
    return mj.MjModel.from_xml_path(str(SCENE))


def demonstrate(pose: np.ndarray) -> tuple[np.ndarray | None, str]:
    model = worker_model()
    place(model, pose)
    try:
        targets = expert_approach(model)
        paths = approach_from_park(model, pickup_plan(model, targets, lift_only=True))
        cycle = PickupCycle(model, paths, initial_path="align")
        cycle.move("align", 1.6)
        cycle.grasp()
        cycle.raise_holder()
        return targets, ""
    except (ValueError, CycleError) as exc:
        return None, str(exc)


class PickupPolicy:
    """Multi-output kernel regression: one 3D feature vector to 26 x 7 commands."""
    def __init__(self, path: Path | str=WEIGHTS) -> None:
        with np.load(path, allow_pickle=False) as data:
            x, y = data["poses"], data["targets"]
        self.predict = RBFInterpolator((x - CENTER) / RANGE, y, kernel="cubic", smoothing=.0001)

    def __call__(self, pose: np.ndarray) -> np.ndarray:
        x = (np.asarray(pose) - CENTER) / RANGE
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1.1:
            raise ValueError("Pose outside the pickup workspace")
        return self.predict(x[None])[0]


def train(count: int, workers: int) -> None:
    cases = poses(count, 42)
    accepted, targets = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pose, (target, error) in zip(cases, pool.map(demonstrate, cases), strict=True):
            if error:
                print("Rejected", pose.round(4), error, flush=True)
                continue
            accepted.append(pose)
            targets.append(target)
            print("Lift verified", len(accepted), pose.round(4), flush=True)
    if len(accepted) < 12:
        raise RuntimeError("Not enough successful examples")
    np.savez_compressed(WEIGHTS, poses=accepted, targets=targets, attempted=cases)
    print(f"Saved {len(accepted)}/{len(cases)} demonstrations to {WEIGHTS}")
