"""Sample visual-mesh penetration and separation for an archived record."""
import argparse
import json
from pathlib import Path

from coforobo.audit.check_shell import measure


def main() -> None:
    parser = argparse.ArgumentParser(description=measure.__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-initial', action='store_true')
    parser.add_argument('--times', type=int, nargs='+',
                        default=[5600, 13000, 22000, 28000, 35000, 37500,
                                 38500, 39100, 40160, 41200, 43000])
    args = parser.parse_args()
    result = measure(args.folder, args.times, include_initial=args.include_initial)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result.get('left'), result.get('right'))


if __name__ == '__main__':
    main()
