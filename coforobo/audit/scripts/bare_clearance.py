"""Run triangle clearance checks for a bare record."""
import argparse
from pathlib import Path

from coforobo.audit.bare_clearance import inspect
from coforobo.util import load, save


def main() -> None:
    p = argparse.ArgumentParser(description=inspect.__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = inspect(args.folder)
    output = args.folder.parent / (args.folder.name + '_mesh.json')
    if args.check:
        if load(output) != result:
            raise ValueError('Different triangle checks')
    else:
        save(output, result)


if __name__ == '__main__':
    main()
