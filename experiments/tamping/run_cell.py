"""One fixed-seed demonstration, no automatic retries."""
import argparse
from pathlib import Path

from experiments.common.cell import Domain
from experiments.common.cell_teacher import Teacher


def run(folder, seed, *, level=1., closure=1., speed=11., release=.91, dwell=0, stress=None):
    if folder.exists():
        raise FileExistsError(folder)
    t = Teacher(Domain.draw(seed, stress=stress))
    for key, v in [('pickup', closure), ('grind', dwell), ('level', level), ('tamp', speed), ('release', release)]:
        t.act(key, v)
        print(t.tick, key, t.stage, t.error, t.spread, t.bed.lost, flush=True)
        if t.error:
            break
    return t.record(folder, 'privileged-ik')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--level', type=float, default=1.)
    p.add_argument('--closure', type=float, default=1.)
    p.add_argument('--dwell', type=int, default=0)
    p.add_argument('--speed', type=float, default=11.)
    p.add_argument('--release', type=float, default=.91)
    p.add_argument('--stress')
    result = run(**vars(p.parse_args()))
    print(result)
    raise SystemExit(0 if result['eligible'] else 1)
