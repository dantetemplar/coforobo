"""Audit hand/wrist clearance for a held-press record."""
import argparse
from pathlib import Path

from coforobo.audit.held_audit import inspect
from coforobo.util import save


def main() -> None:
    p = argparse.ArgumentParser(description=inspect.__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = inspect(args.folder)
    save(args.folder / 'hands_wrists.json', result)
    print(result)


if __name__ == '__main__':
    main()
