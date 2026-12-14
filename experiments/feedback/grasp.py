"""Tactile confirmation before lift and an isolated left-hand command-loss fault."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.common.policy import OUT


class HandFault:
    """Plant-side sample and hold. Never change qpos, forces or sensor readings."""
    def __init__(self, start=4700, end=5460):
        self.start, self.end = start, end
        self.last = None

    def apply(self, t, command):
        if t < self.start:
            self.last = command[24:31].copy()
            return command
        result = command.copy()
        if t >= self.end:
            # Slew limit after communication returns, not a jump to closed fingers.
            self.last += np.clip(command[24:31]-self.last, -.0006, .0006)
        result[24:31] = self.last
        return result


class ConfirmGrip:
    """Causal gate. Inputs: hand commands and measured left tactile channels only."""
    def __init__(self):
        self.valid = self.unloaded = self.holds = 0
        self.confirmed = False
        self.trace = []

    def observe(self, cells):
        if cells.shape != (33,) or not np.isfinite(cells).all() or np.any(cells < 0.):
            raise ValueError('Bad hand measurement')
        supported = cells[:21].reshape(3, 7).sum(1).min() > .5
        self.valid = self.valid+1 if supported else 0
        self.unloaded = 0 if supported else self.unloaded+1

    def wait(self, target):
        from coforobo.world.grind import CycleError
        if self.confirmed and self.unloaded >= 20:
            raise CycleError('Lost tactile support after closure')
        if target[25] > .12 and self.valid >= 40:
            self.confirmed = True
        hold = target[25] > .12 and not self.confirmed
        if hold:
            self.holds += 1
            if self.holds > 10:
                raise CycleError('Unconfirmed tactile grip; refuse lift')
        self.trace.append(hold)
        return hold


def run_one(job):
    from experiments.common.feedback_trial import trial
    folder, seed, mode = job
    gate = ConfirmGrip() if mode != 'original' else None
    fault = HandFault() if mode != 'clean' else None
    trial((folder, 0, 'stationary', True, mode), seed=seed, gate=gate, fault=fault)
    row = json.loads((folder/mode/'result.json').read_text())
    print(mode, row['task_success'], row.get('wait_ms'), row.get('failure', ''), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=OUT/'grip_608131')
    p.add_argument('--seed', type=int, default=608131)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(3, mp_context=get_context('spawn')) as pool:
        list(pool.map(run_one, [(args.folder, args.seed, mode) for mode in ('original', 'tactile', 'clean')]))
