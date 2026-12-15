"""Export an audited episode into the compact causal IL dataset."""
import argparse
from pathlib import Path

from coforobo.dataset import export


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    print(export(args.folder, args.dest))


if __name__ == '__main__':
    main()
