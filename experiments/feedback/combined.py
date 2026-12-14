"""Frozen integrated stress test: tool impulse, missing hand commands and moving fixture."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

from experiments.common.feedback_trial import trial
from experiments.feedback.grasp import ConfirmGrip, HandFault
from experiments.feedback.moving import Translation
from experiments.common.policy import OUT
from experiments.feedback.refresh import StationVision


def run(case):
    folder, seed, index = case
    stem = f'{index:02d}'
    trial((folder, index, 'push', True, stem), seed=seed, gate=ConfirmGrip(), fault=HandFault(),
          fixture=Translation(1 if index % 2 == 0 else -1, True, start=5750), refresh=StationVision())
    row = json.loads((folder/stem/'result.json').read_text())
    print(stem, row['task_success'], row['adaptation'], row['station'], row.get('failure'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=OUT/'combined_714825')
    p.add_argument('--seed', type=int, default=714825)
    p.add_argument('--count', type=int, default=2, choices=range(1, 13))
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(2, mp_context=get_context('spawn')) as pool:
        list(pool.map(run, [(args.folder, args.seed, i) for i in range(args.count)]))
