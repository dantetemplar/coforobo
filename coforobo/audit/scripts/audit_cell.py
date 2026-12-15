"""Replay and verify one saved cell episode."""
import argparse
from pathlib import Path

from coforobo.audit.audit_cell import verify
from coforobo.util import save


def main() -> None:
    p = argparse.ArgumentParser(description=verify.__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = verify(args.folder)
    save(args.folder / 'audit.json', result)
    print(result['steps'], max(result['errors'].values()),
          result['shell']['left'], result['shell']['right'])


if __name__ == '__main__':
    main()
