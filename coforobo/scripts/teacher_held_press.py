"""Run the privileged held-press teacher branch."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.teacher.held_press import PLACE, HeldTamp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', type=Path)
    parser.add_argument('--place', type=float, nargs=5)
    parser.add_argument('--right', type=float, nargs=2, default=[55., .115])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--support', nargs=2, type=float, default=[6., 1.])
    args = parser.parse_args()
    run = HeldTamp.resume(args.branch)
    run.cell.free_left = False
    try:
        run.place(*(args.place or PLACE))
        if args.checkpoint:
            run.checkpoint(args.checkpoint)
        run.cell.support_n = args.support[0]
        run.cell.response = args.support[1] * 1e-6
        run.pickup(yaw_end=args.right[0], incline=args.right[1])
        run.press()
        run.put_back()
    finally:
        run.status('end')
        t = run.cell.trace
        load = np.asarray(t['tamp_n']) > .5
        if load.any():
            h = np.asarray(t['heel_n'])[load]
            print('contact', load.sum(), 'heel minimum', h.min(), 'unloaded', (h <= .1).sum(),
                  'peak', max(t['tamp_n']), 'grip min', np.min(t['grip_n'], axis=0))


if __name__ == '__main__':
    main()
