"""Matched physical stress test of stale approach frames, not a real-time simulation.

Only the GRU's image input goes through a causal FIFO. DINO and joint feedback
remain live. Same start and horizontal impulse at the original or late time.
"""
import argparse
from collections import deque
import json
from statistics import median
import subprocess
import sys
import time

from coforobo.night.night_shift import ROOT, NIGHT, atomic, stamp, verify

DELAYS = (0, 100, 300)
SEED = 79533
COUNT = 6


class FrameDelay:
    def __init__(self, milliseconds):
        if milliseconds not in (*DELAYS, 600):
            raise ValueError('Unknown frame delay')
        self.history = deque(maxlen=milliseconds//100 + 1)

    def __call__(self, pixels):
        self.history.append(pixels.copy())
        return self.history[0]


def timing(original, late, index):
    # Alternate ordinary and late events within the same six scenes. Leave
    # the original force vector and duration untouched. 2680 ms was the last
    # training onset; all late events are outside the training time range.
    return [2850 + 50*index if late else original[0], *original[1:]]


def single(index, late, delay):
    from coforobo.night.night_trial import condition
    scene, original = condition(SEED, index, 'push')
    return simulate(SEED, index, 'late' if late else 'ordinary', scene, timing(original, late, index), delay)


def simulate(seed, index, suite, scene, impulse, delay, *, extend=False, synchronize=False):
    import mujoco as mj
    import numpy as np
    import torch
    from coforobo.world.grind import CycleError
    from coforobo.perception.head_camera import ROWS, COLS
    from coforobo.world.pickup import SCENE
    from coforobo.policies.run_dino import episode
    from coforobo.policies.run_stream import StreamingActor
    from coforobo.perception.sensor_series import checkpoint_sha

    class Lagged(StreamingActor):
        def __init__(self):
            super().__init__(NIGHT / 'stream_v1.pt')
            self.queue = FrameDelay(delay)
            self.joints = FrameDelay(delay) if synchronize else None

        def residual_encoders(self, q):
            if self.joints is None:
                return q
            # Both queues advance exactly once per GRU invocation. Copy the
            # raw pose paired to this image, not the current servo state later.
            return torch.from_numpy(self.joints(q.numpy()))

        def residual_pixels(self, rgb):
            return self.queue(super().residual_pixels(rgb))

    torch.set_num_threads(1)
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.body('grinder').pos[:2] += scene[3:]
    actor = Lagged()
    if extend:
        actor.elbow_lock_z = 3.
    row = dict(method='stream_v1', checkpoint=checkpoint_sha('stream_v1'), seed=seed, index=index,
               scene=scene.tolist(), push=impulse, delay=delay, suite=suite)
    if suite not in ('ordinary', 'late'):
        row['elbow_lock_z'] = actor.elbow_lock_z
        row['gru_joint_delay'] = delay if synchronize else 0
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        try:
            row.update(episode(model, renderer, scene, actor=actor, push=impulse, telemetry=row))
        except (CycleError, ValueError) as error:
            row['failure'] = str(error)
    if actor.log:
        diagnostics = actor.diagnostics()
        for key in ('stream_active', 'stream_locked'):
            ids = np.flatnonzero(diagnostics[key])
            row[key+'_ms'] = int(ids[0] * actor.decision_ms) if len(ids) else None
    return row


def jobs():
    for i in range(COUNT):
        for label in ('ordinary', 'late'):
            for delay in DELAYS:
                yield i, label, delay, f'{i:02d}_{label}_{delay:03d}'


def summary(rows):
    table = []
    for suite in ('ordinary', 'late'):
        pairs = {}
        for row in rows:
            if row['suite'] != suite:
                continue
            index = row['index']
            members = pairs.setdefault(index, {})
            if row['delay'] in members:
                raise ValueError('Duplicate FIFO setting')
            if members:
                other = next(iter(members.values()))
                if (other['scene'], other['push']) != (row['scene'], row['push']):
                    raise ValueError('Mismatched paired reset')
            members[row['delay']] = row
        matched = [group for group in pairs.values() if set(group) == set(DELAYS)]
        for delay in DELAYS:
            trials = [group[delay] for group in matched]
            lag = [r['stream_active_ms']-r['push'][0] for r in trials if r.get('stream_active_ms') is not None]
            detections = [t for t in lag if t >= 0]
            table.append(dict(suite=suite, delay=delay, total=len(trials),
                              success=sum('failure' not in r and r.get('dose') == 1 for r in trials),
                              no_detection=len(trials)-len(lag), premature=sum(t < 0 for t in lag),
                              response_ms=median(detections) if detections else None))
    return table


def read_study(directory, complete=False):
    from coforobo.perception.sensor_series import checkpoint_sha
    checkpoint = checkpoint_sha('stream_v1')
    rows = {}
    for i, label, delay, stem in jobs():
        path = directory / (stem + '.json')
        if not path.exists():
            if complete:
                raise RuntimeError(f'Missing run: {stem}')
            continue
        row = json.loads(path.read_text())
        identity = (row['seed'], row['index'], row['suite'], row['delay'], row['method'], row['checkpoint'])
        if identity != (SEED, i, label, delay, 'stream_v1', checkpoint):
            raise ValueError(f'Wrong trial configuration: {stem}')
        rows[stem] = row
    if rows:
        verify(rows)
    return dict(observed=len(rows), planned=COUNT*2*len(DELAYS), table=summary(rows.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--until', type=int)
    parser.add_argument('--trial', nargs=3)
    args = parser.parse_args()
    if args.trial:
        index, label, delay = args.trial
        print(json.dumps(single(int(index), label == 'late', int(delay)), allow_nan=False))
        return
    folder = NIGHT / f'delay_{SEED}'
    folder.mkdir(exist_ok=True, parents=True)
    if not (args.verify or args.report):
        for index, label, delay, stem in jobs():
            if ((args.until and time.time() >= args.until-300) or (NIGHT / 'STOP').exists()
                    or (folder / 'STOP').exists()):
                break
            target = folder / (stem+'.json')
            if target.exists():
                continue
            cmd = [sys.executable, '-u', '-m', 'coforobo.night.delay_series', '--trial', str(index), label, str(delay)]
            print(stamp(time.time()), 'start', stem, flush=True)
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=300, cwd=ROOT)
            row = json.loads(result.stdout.strip().splitlines()[-1])
            atomic(target, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), row.get('failure', 'pass'), flush=True)
    report = read_study(folder, complete=args.verify)
    for row in report['table']:
        print(row)


if __name__ == '__main__':
    main()
