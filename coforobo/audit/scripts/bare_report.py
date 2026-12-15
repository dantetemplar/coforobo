"""Build or verify a bare prefix cohort review."""
import argparse
from pathlib import Path

from coforobo.audit.bare_report import review
from coforobo.util import load, save


def main() -> None:
    p = argparse.ArgumentParser(description=review.__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('series')
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = review(args.root, args.series)
    output = args.root / f'{args.series}_review.json'
    if args.check:
        if result != load(output):
            raise ValueError('Changed prefix cohort')
    else:
        save(output, result)
    print(result['counts'])


if __name__ == '__main__':
    main()
