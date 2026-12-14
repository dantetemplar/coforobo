"""One randomized reset for a normal video. Challenges remain separate experiments."""
import secrets

import numpy as np

from experiments.common.policy import OUT


def reset_scene(seed, *, vary_station=False):
    """Draw an unforced start pose inside the policy workspace, heel entirely on the mat."""
    from coforobo.world.pickup_bc import CENTER, RANGE
    rng = np.random.default_rng(seed)
    for _ in range(128):
        pose = CENTER+RANGE*rng.uniform(-1., 1., 3)
        yaw = np.deg2rad(pose[2])
        heel = pose[:2]-.175*np.array([np.cos(yaw), np.sin(yaw)])
        if np.all(abs(heel-[.39, 0.])+.012 <= [.17, .127]):
            station = rng.uniform(-.006, .006, 2) if vary_station else np.zeros(2)
            return np.r_[pose, station]
    raise ValueError('Unable to place portafilter on mat')


def add_options(group):
    group.add_argument('--demo', nargs='?', const='clean', choices=('clean', 'xy'),
                       help='One random initial pose, no push. xy also varies initial grinder position.')
    group.add_argument('--stress-demo', choices=('combined', 'xy'),
                       help='Explicit challenge only: tool impulse, delayed fingers and moving station')


def demonstrate(args, policy_name, factory, stress_run):
    import json
    import torch
    from experiments.common.feedback_trial import trial
    from experiments.common.feedback_video import render
    seed = args.seed if args.seed is not None else secrets.randbelow(2**30)
    mode = args.stress_demo or args.demo
    category = 'stress' if args.stress_demo else 'reset'
    folder = args.output or OUT/'demos'/f'{policy_name}_{seed}_{category}_{mode}'
    folder.mkdir(parents=True, exist_ok=False)
    print('Seed', seed, 'output:', folder, flush=True)
    name = f'00_{mode}'
    if args.stress_demo:
        stress_run(folder, seed, mode)
    else:
        torch.set_num_threads(1)
        suite = 'reset_xy' if mode == 'xy' else 'reset'
        trial((folder, 0, suite, True, name), seed=seed, student=factory(args.root))
    dest = folder/name
    row = json.loads((dest/'result.json').read_text())
    print('Initial x, y, yaw:', row['scene'][:3], flush=True)
    if not row['task_success']:
        raise SystemExit(row.get('failure', 'Incomplete cycle'))
    render(dest)
