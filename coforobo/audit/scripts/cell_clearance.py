"""Run visual-mesh clearance checks for a cell record."""
import argparse
from pathlib import Path

from coforobo.audit.cell_clearance import inspect
from coforobo.util import save


def main() -> None:
    p = argparse.ArgumentParser(description=inspect.__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--stride', type=int, default=100)
    args = p.parse_args()
    if not 1 <= args.stride <= 100:
        p.error('Choose a stride in 1..100 ms')
    report = inspect(args.folder, args.stride)
    save(args.folder / 'clearance.json', report)
    print(report)
    raise SystemExit(int(bool(report['intersections'])))


if __name__ == '__main__':
    main()
