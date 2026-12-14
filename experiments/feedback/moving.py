"""Paired physical trials. Prescribed smooth fixture translation, never a tool reset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.common.policy import OUT


@dataclass(frozen=True)
class Translation:
    direction: int
    moving: bool
    start: int = 5250
    duration: int = 600

    def path(self, scene):
        if self.direction not in (-1, 1) or not (1200 < self.start < self.start+self.duration < 9000):
            raise ValueError('Invalid fixture motion')
        u = np.clip((np.arange(28200)-self.start)/self.duration, 0., 1.)
        smooth = u**3*(10.-15.*u+6.*u**2)
        x = self.direction*(.010*smooth*self.moving-.005)
        return np.column_stack((x, np.full(len(x), scene[4])))


def run_one(job):
    from experiments.common.feedback_trial import trial
    from experiments.feedback.refresh import StationVision
    folder, seed, index, mode = job
    motion = Translation(1 if index % 2 == 0 else -1, mode != 'static')
    vision = None if mode == 'original' else StationVision()
    stem = f'{index:02d}_{mode}'
    trial((folder, index, 'stationary', True, stem), seed=seed, fixture=motion, refresh=vision)
    row = json.loads((folder/stem/'result.json').read_text())
    print(stem, row['task_success'], row['station'], row.get('failure', ''), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=OUT/'station_652017')
    p.add_argument('--seed', type=int, default=652017)
    p.add_argument('--count', type=int, default=2, choices=range(1, 13))
    p.add_argument('--workers', type=int, default=3, choices=range(1, 5))
    args = p.parse_args()
    jobs = [(args.folder, args.seed, i, mode) for i in range(args.count)
            for mode in ('original', 'live', 'static')]
    args.folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(run_one, jobs))


if __name__ == '__main__':
    main()
