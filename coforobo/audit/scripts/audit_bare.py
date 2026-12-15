"""Run one archived audit record check."""
import argparse
from pathlib import Path

from coforobo.audit.audit_bare import check
from coforobo.util import load, save


def main() -> None:
    p = argparse.ArgumentParser(description=check.__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('series')
    p.add_argument('index', type=int)
    p.add_argument('mode', choices=('actor', 'physics'))
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = check(args.root, args.series, args.index, args.mode)
    dest = args.root / f'{args.series}{args.index}_{args.mode}.json'
    if args.check:
        if result != load(dest):
            raise ValueError('Different evidence')
    else:
        save(dest, result)
    print({k: v for k, v in result.items() if k not in ('contacts', 'violations')},
          len(result.get('violations', [])))


if __name__ == '__main__':
    main()
