"""Fetch or cache frozen DINOv2 patch features."""
import argparse

import torch

from coforobo.perception.dino_encoder import cache, fetch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.fetch_only:
        fetch()
    else:
        cache()


if __name__ == '__main__':
    main()
