"""Generate offline labels for a held landing from a bare return."""
import argparse
from pathlib import Path

from coforobo.teacher.bare_landing import run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--lean', type=float, default=.115)
    p.add_argument('--sink-mm', type=float, default=.25)
    p.add_argument('--sigma', type=float, default=0.)
    run(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
