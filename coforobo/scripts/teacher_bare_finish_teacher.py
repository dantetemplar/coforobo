"""Generate privileged right-hand labels from a bare landing."""
import argparse
from pathlib import Path

from coforobo.teacher.bare_finish_teacher import run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--yaw-end', type=float, default=25.)
    run(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
