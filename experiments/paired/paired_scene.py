"""Reset-only matched scenes: two initial tool poses, identical robot, material and station draws."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from coforobo.world.pickup_bc import place, park
from coforobo.world.pickup_motion import expert_approach, pickup_plan
from experiments.common.press_cell import Station
from experiments.common.tamp_teacher import grind_paths
from experiments.common.cell_teacher import PROFILES
from experiments.common.tool_geometry import load

# Rows identify motor demonstrations during supervision. Never pass the table or
# a reset identifier to the student. The third and seventh pairs differ in yaw only.
ANCHORS = np.array([
    [354, 56, 52], [421, 43, 29], [368, 35, 44], [410, 70, 42],
    [391, 48, 31], [391, 48, 52], [380, 72, 56], [406, 20, 30],
    [358, 70, 57], [426, 64, 40], [380, 34, 41], [397, 68, 45],
    [415, 33, 26], [415, 33, 44], [372, 53, 43], [403, 54, 46]], dtype=float)
ANCHORS[:, :2] *= .001
N = len(ANCHORS)
EXPOSURE = 500
PREFIX = 600


def station(seed, route, *, jitter=1.):
    if not np.isfinite(jitter) or not 0 <= jitter <= 4:
        raise ValueError('Expected finite jitter multiplier in [0,4]')
    if not 0 <= route < N:
        raise ValueError('Unknown reset family')
    pair = route//2
    cfg = Station.draw(seed*10+pair)
    rng = np.random.default_rng([seed, pair, 807])
    pose = ANCHORS[route]+jitter*rng.uniform(-1, 1, 3)*[.00085, .00085, .35]
    park_xy = np.array([.425, -.075])+rng.uniform([-.017, -.010], [.012, .012])
    heel = pose[:2]-.175*np.array([np.cos(np.radians(pose[2])), np.sin(np.radians(pose[2]))])
    if (np.any(abs(heel-[.39, 0])+.012 > [.17, .127]) or np.any(abs(pose[:2]-[.39, 0])+.043 > [.17, .127])
            or np.any(abs(park_xy-[.39, 0])+.029 > [.17, .127])):
        raise ValueError('Reset outside rubber mat')
    return replace(cfg, pose=tuple(pose)+cfg.pose[3:], park=tuple(park_xy))


def look(model):
    q = park(model)
    path = np.tile(q, (PREFIX, 1))
    t = np.minimum(np.arange(PREFIX)/400., 1.)
    path[:, 22] = .62+.2*t*t*(3.-2.*t)
    path[400:, 22] = .82
    return path


def library(path: Path):
    """Store executable goals, not object coordinates. Only the teacher uses IK."""
    from coforobo.world.pickup_bc import approach_from_park
    m, _ = Station.draw(911).build()
    grips = load(PROFILES)
    bank = []
    for i, pose in enumerate(ANCHORS):
        place(m, pose)
        plan = approach_from_park(m, pickup_plan(m, expert_approach(m), lift_only=True))
        blocks = []
        # Same calibrated pickup as in the full teacher, stopping before transport.
        for name, block in grind_paths(m, grips['left'], paths=plan):
            blocks.append(block[:, 7:52])
            if name == 'pickup':
                break
        track = np.vstack(blocks)
        if track.shape != (6150, 45) or abs(np.diff(track, axis=0)).max() > .004:
            raise ValueError(f'Bad reference {i}')
        bank.append(track)
    bank = np.stack(bank)
    np.testing.assert_array_equal(bank[:, 0], np.tile(look(m)[-1, 7:52], (N, 1)))
    with path.open('xb') as f:
        np.savez_compressed(f, goals=bank, dt=m.opt.timestep)
    print(bank.shape)
