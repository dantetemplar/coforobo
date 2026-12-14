"""Offline teacher only. Collect independent stereo labels and bimanual BC targets."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from coforobo.perception.head_camera import ROWS, COLS, capture
from coforobo.world.motion import smooth_path
from coforobo.world.pickup import PickupCycle
from coforobo.world.pickup_bc import approach_from_park, park, place, scenes, worker_model
from coforobo.world.pickup_motion import pickup_plan
from coforobo.world.robot import OUT


def looking(model):
    start = park(model)
    goal = start.copy()
    goal[model.joint('head_pitch_joint').qposadr.item()] = .82
    return smooth_path([start, goal])


def render(count):
    model = worker_model()
    teacher = PickupCycle(model, {'look': looking(model)}, initial_path='look')
    teacher.move('look', 1.2)
    base = model.body('grinder').pos[:2].copy()
    data = mj.MjData(model)
    samples = scenes(count, 812)
    patches = []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for i, sample in enumerate(samples):
            place(model, sample[:3])
            model.body('grinder').pos[:2] = base + sample[3:]
            mj.mj_resetData(model, data)
            # Use the same scan posture, but reset only the passive scene for each image.
            data.qpos[:52] = teacher.data.qpos[:52]
            mj.mj_forward(model, data)
            pair = capture(renderer, data)
            patches.append(pair.rgb[:, 200:344, 164:340].copy())
            if i % 128 == 0:
                print('stereo', i, flush=True)
    np.savez_compressed(OUT / 'policy/policy_images.npz', patches=patches, labels=samples)


class Recorder(PickupCycle):
    """Record nominal position targets; only selected examples run the full dynamics."""
    def move(self, phase, seconds, *, path=None, reverse=False, hold=False, dwell=0.):
        ref = self.paths[path or phase]
        steps = round(seconds / self.dt)
        t = np.linspace(0., 1., steps + 1)
        q = ref(1. if hold else (1 - t if reverse else t))
        self.targets.append(np.broadcast_to(q, (steps+1, self.model.nq))[:, self.pos])
        self.labels.extend([phase] * (steps+1))
        if self.simulate:
            super().move(phase, seconds, path=path, reverse=reverse, hold=hold, dwell=dwell)


def record(job, *, return_states=False):
    index, sample, simulate = job
    model = worker_model()
    place(model, sample[:3])
    grinder = model.body('grinder').pos[:2]
    base = grinder.copy()
    grinder[:] += sample[3:]
    try:
        paths = approach_from_park(model, pickup_plan(model))
        head = model.joint('head_pitch_joint').qposadr.item()

        def downward(path):
            def target(t):
                q = path(t).copy()
                q[..., head] = .82
                return q
            return target

        paths = {name: downward(path) for name, path in paths.items()}
        paths['look'] = looking(model)
        cycle = Recorder(model, paths, initial_path='look')
        cycle.simulate = simulate
        cycle.targets, cycle.labels = [], []
        cycle.move('look', 1.2)
        cycle.move('align', 1.6)
        cycle.grasp()
        cycle.raise_holder()
        cycle.transport()
        targets = np.vstack(cycle.targets)
        labels = np.asarray(cycle.labels)
        # Include the last sample of every segment for the teacher's stop poses.
        ids = np.union1d(np.arange(0, len(labels), 10),
                         np.flatnonzero(np.r_[labels[1:] != labels[:-1], True]))
        encoders = None
        if simulate:
            if cycle.dose != 1 or cycle.trace['phase'][:len(labels)] != cycle.labels:
                raise ValueError('Teacher needed extra steps or failed dosing')
            states = np.stack(cycle.trace['qpos'])
            if return_states:
                return states
            encoders = states[ids][:, cycle.pos]
        return targets[ids], labels[ids], ids, encoders
    except (ValueError, RuntimeError) as error:
        print('Rejected', index, error, flush=True)
        return None
    finally:
        grinder[:] = base


def actions(count, workers, physical):
    samples = scenes(count, 291)
    jobs = [(i, s, i < physical) for i, s in enumerate(samples)]
    x, y, measured, verified = [], [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(record, jobs)):
            if result is None:
                continue
            targets, labels, ids, encoders = result
            if encoders is not None:
                verified.append(len(x))
                measured.append(encoders)
            x.append(samples[i])
            y.append(targets)
            print('planned', len(x), 'verified', len(verified), flush=True)
    if len(verified) < 3 or len(x) < 32:
        raise RuntimeError('Insufficient expert examples')
    np.savez_compressed(OUT / 'policy/policy_actions.npz', x=x, y=y, verified=verified,
                        measured=measured, labels=labels, ms=ids)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=int)
    p.add_argument('--actions', type=int)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--physical', type=int, default=12)
    args = p.parse_args()
    if args.actions:
        actions(args.actions, args.workers, args.physical)
    if args.images:
        render(args.images)
