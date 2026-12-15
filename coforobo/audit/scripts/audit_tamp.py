"""Audit one tamping episode."""
import argparse
import json
from pathlib import Path

from coforobo.audit.audit_tamp import verify


def main() -> None:
    p = argparse.ArgumentParser(description=verify.__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--release', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = verify(args.folder, args.release)
    with (args.output or args.folder / 'audit.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result)


if __name__ == '__main__':
    main()
