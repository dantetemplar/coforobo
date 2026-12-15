"""Verify physical bottom support for a bare series."""
import argparse
from pathlib import Path

from coforobo.audit.bare_support import verify
from coforobo.util import load, save


def main() -> None:
    p = argparse.ArgumentParser(description=verify.__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('series')
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = verify(args.root, args.series)
    dest = args.root / f'{args.series}_support.json'
    if args.check:
        if load(dest) != result:
            raise ValueError('Changed support evidence')
    else:
        save(dest, result)
    print(result['confirmed'], len(result['records']))


if __name__ == '__main__':
    main()
