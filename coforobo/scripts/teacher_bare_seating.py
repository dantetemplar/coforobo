"""Optimise the teacher fork approach for bare labels."""
import argparse
from pathlib import Path

from coforobo.teacher.bare_seating import probe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'folder', 'dest'):
        p.add_argument(k, type=Path)
    probe(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
