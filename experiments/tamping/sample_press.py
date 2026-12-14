"""Training-only teacher sweep: vary powder, tilt of the loose bed and descent rate."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from coforobo.world.grind import CycleError
from experiments.tamping.press_data import restore
from experiments.common.powder import Batch, Powder
from experiments.common.press_motion import Stroke
from experiments.common.tamp_scene import scene


def sample(folder, output, first, count):
    output.mkdir(exist_ok=False, parents=True)
    with np.load(folder/'branch.npz') as data, np.load(folder/'recent.npz') as history:
        init, recent = dict(data), dict(history)
    model = scene(init['pose'], powder=Powder(Batch.sample(first)), refined=bool(init.get('refined', False)))
    for i in range(count):
        seed = first+i
        batch = Batch.sample(seed, flat=i % 4 == 0)
        speed = float(np.random.default_rng(seed+10000).uniform(8., 14.))
        cycle = restore(model, init, recent, batch)
        stroke = Stroke(init['commands'], speed)
        error = None
        try:
            for command in stroke.down:
                problem = cycle.step(command)
                if problem:
                    raise CycleError(problem)
        except (RuntimeError, FloatingPointError) as exc:
            error = str(exc)
        trace = cycle.trace
        n = len(trace['ctrl'])
        row = dict(seed=seed, batch=asdict(batch), speed=speed, samples=n, failure=error)
        if n:
            sensors = [packet for packet, *_ in cycle.controller.history[:n]]
            progress = np.asarray(trace['depth'])/cycle.powder.stroke
            qpos = np.asarray(trace['qpos'])
            active = np.array(trace['tamp_n']) > .5
            distance = np.linalg.norm(qpos[:, 60:62]-qpos[:, 53:55], axis=1)*1000
            row.update(peak=round(float(max(trace['tamp_n'])), 2), fraction=round(float(progress[-1].mean()), 3),
                       offset=round(float(distance[active].max()), 3) if active.any() else None)
            with (output/f'{seed}.npz').open('xb') as f:
                np.savez_compressed(f, tau=[p.tau for p in sensors], touch=[p.touch for p in sensors],
                                    progress=progress, patch_n=trace['patch_n'], qpos=qpos, ctrl=trace['ctrl'],
                                    distance_mm=stroke.distance[:n])
        with (output/f'{seed}.json').open('x') as out:
            json.dump(row, out, indent=2, allow_nan=False)
        print(seed, n, row.get('fraction'), row.get('peak'), row.get('offset'), error, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('first', type=int)
    parser.add_argument('--count', type=int, default=12)
    args = parser.parse_args()
    sample(args.folder, args.output, args.first, args.count)
