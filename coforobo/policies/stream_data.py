"""Offline-only: paired stereo observations under occlusion, and BC joint corrections.

The body postures come from simulated approach rollouts. The independent slides
use MuJoCo dynamics. We composite them for the *training set only*, never for
evaluation. Targets are changes in action components, not object coordinates.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, BSpline

from coforobo.perception.dino_encoder import crop
from coforobo.perception.head_camera import ROWS, COLS, capture
from coforobo.policies.motor_policy import basis
from coforobo.world.pickup import PickupCycle
from coforobo.world.pickup_bc import place, park, worker_model, scenes
from coforobo.world.robot import OUT
from coforobo.perception.stereo_model import CENTER, SCALE

NIGHT = OUT / 'night'
TIMES = np.arange(1200, 3901, 100)


def posture_bank():
    path = NIGHT / 'postures.npz'
    if path.exists():
        return np.load(path)['states']
    with np.load(OUT / 'policy/policy_actions.npz') as data:
        targets = data['y'][data['verified']]
        ms = data['ms']
        labels = data['labels']
        samples = data['x'][data['verified']]
    states = []
    model = worker_model()
    grinder = model.body('grinder').pos[:2].copy()
    for i, sample in enumerate(samples):
        place(model, sample[:3])
        model.body('grinder').pos[:2] = grinder + sample[3:]
        target = np.zeros(model.nq)
        target[7:52] = targets[i, 0]
        cycle = PickupCycle(model, {'init': lambda _: target}, initial_path='init')
        for k, action in enumerate(CubicSpline(ms, targets[i])(np.arange(TIMES[-1]+1))):
            target[7:52] = action
            cycle.step(labels[np.searchsorted(ms, k)], target)
        states.append(np.stack(cycle.trace['qpos'])[TIMES, :52])
        print('posture', i+1, flush=True)
    model.body('grinder').pos[:2] = grinder
    np.savez_compressed(path, states=states)
    return np.stack(states)


def joint_teacher():
    # Recreate the training-only projection of left joint targets used by train_dino.
    from coforobo.perception.dino_features import TRAIN
    with np.load(OUT / 'policy/motor_bc.npz') as data:
        spline = BSpline(data['knots'], data['weights'].transpose(1, 0, 2), 3)
        grip = spline(5000)[:, 17:24]
    with np.load(OUT / 'policy/policy_images.npz') as data:
        q = basis((data['labels'] - CENTER)/SCALE) @ grip
    center = q[:TRAIN].mean(0)
    _, singular, vec = np.linalg.svd((q-center)[:TRAIN], full_matrices=False)
    projection = vec[:4].T * np.sqrt(TRAIN) / singular[:4]

    def encode(s):
        return (basis((s - CENTER) / SCALE) @ grip - center) @ projection
    return encode


def slide(model, data, scene, rng):
    place(model, scene[:3])
    mj.mj_resetData(model, data)
    data.qpos[:] = park(model)
    data.ctrl[:] = data.qpos[7:52]
    body = model.body('basket').id
    start = int(rng.integers(1310, 2680))
    direction = rng.uniform(-np.pi, np.pi)
    magnitude = 0 if rng.random() < .28 else rng.uniform(6., 10.)
    force = magnitude * np.array([np.cos(direction), np.sin(direction)])
    history = []
    for k in range(-50, 201):
        data.xfrc_applied[body, :2] = force if 0 <= k < 25 else 0.
        mj.mj_step(model, data)
        history.append(data.qpos[53:].copy())
    return np.array(history)[np.clip(TIMES-start, 0, 200)+50]


def collect(count, seed, path):
    bank = posture_bank()
    teacher = joint_teacher()
    rng = np.random.default_rng(seed)
    model = worker_model()
    grinder = model.body('grinder').pos[:2].copy()
    data = mj.MjData(model)
    frames, encoders, labels, moved = [], [], [], []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for scene in scenes(count*3, seed):
            model.body('grinder').pos[:2] = grinder + scene[3:]
            tool = slide(model, data, scene, rng)
            contexts = np.tile(scene, (len(tool), 1))
            contexts[:, :2] = tool[:, :2]
            contexts[:, 2] = 45 + np.degrees(2*np.arctan2(tool[:, -1], tool[:, 3]))
            if abs((contexts-CENTER)/SCALE).max() > 1.05:
                continue
            # Independent arm posture so a network cannot infer tool motion from
            # the demonstration's arm target. Include tiny head jitter.
            robot = bank[rng.integers(len(bank))].copy()
            robot[:, 22] += rng.normal(0., .00025, size=len(robot))
            track = []
            for q, holder in zip(robot, tool, strict=True):
                data.qpos[:52] = q
                data.qpos[53:] = holder
                mj.mj_forward(model, data)
                rgb = crop(capture(renderer, data).rgb)
                # Fixed workspace patch only; no online alignment or geometry.
                track.append(rgb[:, 48:112, 74:154].mean(-1).astype(np.uint8))
            code = teacher(contexts)
            frames.append(track)
            encoders.append(robot[:, 7:52])
            labels.append(code)
            moved.append(np.linalg.norm(contexts[:, :2]-contexts[0, :2], axis=-1) > .003)
            if len(frames) % 16 == 0:
                print(f'{len(frames)} / {count} tracks', flush=True)
            if len(frames) == count:
                break
    if len(frames) != count:
        raise ValueError('Not enough in-range slides')
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp, frames=frames, encoders=encoders, codes=labels, moved=moved)
    tmp.replace(path)
    print(path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--seed', type=int, default=3301)
    args = parser.parse_args()
    NIGHT.mkdir(parents=True, exist_ok=True)
    collect(args.count, args.seed, Path(NIGHT / f'tracks_{args.seed}.npz'))
