"""Generate a short physical teacher branch from a pickup."""
import argparse
from pathlib import Path

from coforobo.teacher.press_data import prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--profiles', type=Path)
    args = parser.parse_args()
    prefix(args.folder, args.seed, args.profiles)


if __name__ == '__main__':
    main()
