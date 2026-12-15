"""Generate offline left/right wrist labels for a pickup grasp."""
import argparse
from pathlib import Path

from coforobo.teacher.bare_labels import collect


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('index', type=int, choices=range(5))
    p.add_argument('--incline', type=float, default=9.18)
    p.add_argument('--yaw', type=float, default=14.)
    p.add_argument('--raise-mm', type=float, default=4.05)
    p.add_argument('--side', type=float, default=0.)
    p.add_argument('--down', type=float, default=0.)
    p.add_argument('--margin', type=float, default=0.)
    collect(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
