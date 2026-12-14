"""One physical demo with a fixed, explicitly selected joint checkpoint."""
import argparse
from pathlib import Path

import torch

from experiments.common.demo import add_options, demonstrate
from experiments.common.feedback_trial import trial
from experiments.ppo.joint_policy import load_actor
from experiments.transformer.run_attn import DEFAULT as BASE
from experiments.transformer.run_student import challenge, stress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=BASE)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path)
    add_options(parser.add_mutually_exclusive_group(required=True))
    args = parser.parse_args()
    torch.set_num_threads(1)

    def policy(folder):
        return load_actor(folder, args.checkpoint)

    def disturbed(folder, seed, mode):
        fixture, fault = stress(seed, 0, False, True)
        if mode == 'xy':
            fixture = challenge(seed, 0)
        return trial((folder, 0, 'push', True, '00_'+mode), student=policy(args.root),
                     seed=seed, fixture=fixture, fault=fault)

    demonstrate(args, 'joint', policy, disturbed)


if __name__ == '__main__':
    main()
