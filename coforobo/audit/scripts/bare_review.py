"""Run bare mesh/contact review or pickup movie export."""
import argparse
from pathlib import Path

from coforobo.audit.bare_review import audit, pickup_movie


def main() -> None:
    p = argparse.ArgumentParser(description=audit.__doc__)
    p.add_argument('dest', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--pickup-movie', action='store_true')
    args = p.parse_args()
    if args.pickup_movie:
        pickup_movie(args.dest)
    else:
        audit(args.dest, args.check)


if __name__ == '__main__':
    main()
