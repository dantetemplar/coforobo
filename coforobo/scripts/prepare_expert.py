"""Prepare a fixed-torso expert reference from official teacher labels."""

from __future__ import annotations

import argparse
from pathlib import Path

from coforobo.expert.reference import build_fixed_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--continuation', type=Path)
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    path = build_fixed_reference(args.source, args.continuation, args.destination, args.stride)
    print(path)


if __name__ == '__main__':
    main()
