"""Collect offline approach tracks with independent physical perturbations of the holder."""
import argparse
import mujoco as mj
import numpy as np

from coforobo.perception.eye_feedback import patch, normalize
from coforobo.perception.head_camera import COLS, ROWS, capture
from coforobo.world.pickup_bc import park, place, scenes, worker_model
from coforobo.world.robot import OUT


def collect(count):
    rng = np.random.default_rng(167)
    model = worker_model()
    base = model.body('grinder').pos[:2].copy()
    with np.load(OUT / 'policy/policy_actions.npz') as data:
        measured = data['measured']
        ms = data['ms']
    data = mj.MjData(model)
    body = model.body('basket').id
    times = np.arange(1200, 3201, 100)
    observations, truth, impulses = [], [], []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for scene in scenes(count * 3, 2103):
            place(model, scene[:3])
            model.body('grinder').pos[:2] = base + scene[3:]
            mj.mj_resetData(model, data)
            data.qpos[:] = park(model)
            data.ctrl[:] = data.qpos[7:52]
            # Free slide under a 25 ms disturbance. No attachment or object
            # pose edits. Stationary before and after the integration interval.
            start = rng.integers(1260, 2610)
            angle = rng.uniform(-np.pi, np.pi)
            force = rng.uniform(6., 10.) if rng.random() > .25 else 0.
            impulse = force * np.array([np.cos(angle), np.sin(angle)])
            states = []
            for i in range(-50, 201):
                data.xfrc_applied[body, :2] = impulse if 0 <= i < 25 else 0.
                mj.mj_step(model, data)
                states.append(data.qpos[53:].copy())
            if np.max(abs(normalize(states[-1][:2]))) > 1.03:
                continue
            # Independent teacher arm postures provide realistic occlusion.
            # The robot is only a rendering prop in this offline dataset.
            teacher = measured[rng.integers(len(measured))]
            data.qpos[:7] = model.qpos0[:7]
            data.qpos[:3] += rng.normal(0, .001, 3)
            data.qpos[4:7] += rng.normal(0, .0025, 3)
            data.qpos[3:7] /= np.linalg.norm(data.qpos[3:7])
            views, xy = [], []
            for t in times:
                data.qpos[7:52] = teacher[np.searchsorted(ms, t)]
                data.qpos[53:] = states[np.clip(t-start, 0, 200)+50]
                mj.mj_forward(model, data)
                views.append(patch(capture(renderer, data)))
                xy.append(data.qpos[53:55].copy())
            observations.append(views)
            truth.append(xy)
            impulses.append([start, *impulse])
            if len(truth) % 32 == 0:
                print('Collected', len(truth), flush=True)
            if len(truth) == count:
                break
    if len(truth) != count:
        raise ValueError('Insufficient in-workspace slides')
    np.savez_compressed(OUT / 'feedback/feedback_data.npz', patches=observations, xy=truth,
                        times=times, impulses=impulses)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=384)
    collect(p.parse_args().count)
