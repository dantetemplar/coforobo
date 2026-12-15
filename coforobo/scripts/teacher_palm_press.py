"""Run the privileged palm-press teacher."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.env.press_cell import Station
from coforobo.teacher.palm_press import Tamp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', type=Path)
    p.add_argument('--seed', type=int, default=831091)
    p.add_argument('--grip', type=float, nargs='+')
    p.add_argument('--press', type=float, nargs='+')
    p.add_argument('--checkpoint', type=Path)
    args = p.parse_args()
    run = Tamp.resume(args.prefix) if args.prefix else Tamp(Station.draw(args.seed))
    if not args.prefix:
        run.prepare()
    try:
        if args.prefix and (args.prefix / 'paths.npz').exists():
            with np.load(args.prefix / 'paths.npz') as data:
                for name in data.files:
                    setattr(run, name, data[name])
            run.execute('settle', np.tile(run.last, (10, 1)))
        else:
            run.pickup(*(args.grip or []))
        if args.checkpoint:
            run.checkpoint(args.checkpoint)
            with (args.checkpoint / 'paths.npz').open('xb') as f:
                np.savez(f, **{k: getattr(run, k) for k in
                               ('vertical', 'closed', 'limits', 'carry', 'lift', 'descend')})
        run.press(*(args.press or []))
        run.put_back()
    finally:
        if run.tick:
            run.check('final')


if __name__ == '__main__':
    main()
