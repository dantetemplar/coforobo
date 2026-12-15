"""Fit the causal support-load fusion weights."""
import argparse
from pathlib import Path

from coforobo.control.fusion import FOLDER, fit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    args = p.parse_args()
    fit([args.folder / f'{name}.npz' for name in ('demo', 'control')], args.folder / 'fusion.npz')


if __name__ == '__main__':
    main()
