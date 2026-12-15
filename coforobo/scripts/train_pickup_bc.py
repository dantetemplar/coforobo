"""Train the pose-conditioned pickup approach/lift policy."""
import argparse

from coforobo.policy.pickup_bc import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    train(args.count, args.workers)


if __name__ == '__main__':
    main()
