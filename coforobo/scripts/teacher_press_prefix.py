"""Run the privileged press teacher after a pickup."""
import argparse
from pathlib import Path

from coforobo.env.press_cell import Station
from coforobo.teacher.press_prefix import PressTeacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    args = parser.parse_args()
    teacher = PressTeacher(Station.draw(args.seed))
    teacher.prepare()
    teacher.checkpoint(args.folder)


if __name__ == '__main__':
    main()
