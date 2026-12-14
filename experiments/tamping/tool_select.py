"""Nominal-material validation of conservative stress training. No finger-count reward."""
import argparse
from pathlib import Path

import numpy as np

from experiments.common.tool_geometry import VERSION
from experiments.common.tool_rig import Trials
from experiments.tamping.train_tool import evaluate


def select(folder, output):
    with np.load(folder/'policy.npz') as data:
        candidates = data['candidates']
    env = Trials('right')
    loads = [[0.]*6, [2., -1., 0., 0., .085, 0.], [-1., 1., 13., -.065, 0., 0.], [1., 1., 0., -.08, .06, 0.]]
    results = np.stack([evaluate(env, candidates, force=f) for f in loads])
    best = int(results[:, :, 0].min(0).argmax())
    output.mkdir(exist_ok=False, parents=True)
    with (output/'policy.npz').open('xb') as f:
        np.savez(f, action=candidates[best], version=VERSION, side='right', validation=results,
                 selected=best, candidates=candidates, loads=loads)
    print(best, results[:, best])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    select(args.folder, args.output)
