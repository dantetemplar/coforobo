"""Pre-commit or create an evaluation protocol file."""
import argparse
from pathlib import Path

from coforobo.audit.protocol import PROTOCOL, register
from coforobo.util import save


def main() -> None:
    p = argparse.ArgumentParser(description=register.__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('files', nargs='*', type=Path)
    args = p.parse_args()
    if args.files:
        register(args.folder, args.files)
    else:
        args.folder.mkdir(exist_ok=False, parents=True)
        save(args.folder / 'protocol.json', PROTOCOL)


if __name__ == '__main__':
    main()
