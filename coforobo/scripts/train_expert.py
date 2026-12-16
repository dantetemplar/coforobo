"""Train the Stage 1b state-space PPO expert."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    from coforobo.expert.env import EnvConfig
    from coforobo.expert.ppo import PPOConfig, train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, required=True, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    # The default local invocation is a smoke test. Modal sets all three.
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--envs', type=int)
    parser.add_argument('--rollout', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--minibatch', type=int, default=512)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--min-horizon', type=int, default=100)
    parser.add_argument('--max-horizon', type=int, default=300)
    parser.add_argument('--noise-max', type=float, default=.002)
    parser.add_argument('--push-prob', type=float, default=.25)
    parser.add_argument('--push-strength', type=float, default=1.)
    parser.add_argument('--action-scale', type=float, default=.0015)
    args = parser.parse_args()
    cfg = PPOConfig(total_iterations=args.iterations, rollout_steps=args.rollout,
                    num_envs=len(args.ref) if args.envs is None else args.envs,
                    epochs=args.epochs, minibatch=args.minibatch,
                    lr=args.lr, seed=args.seed, save_every=args.save_every,
                    min_horizon=args.min_horizon, max_horizon=args.max_horizon,
                    noise_max=args.noise_max, push_prob=args.push_prob,
                    push_strength=args.push_strength)
    env = EnvConfig(action_scale=args.action_scale)
    path = train(args.ref, args.out, cfg, env)
    print(path)


if __name__ == '__main__':
    main()
