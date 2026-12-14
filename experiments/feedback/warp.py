"""One full Wbc-H2-Pickup trial with live stereo and an isolated result directory."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_warp import check, limits, load
from coforobo.world.wrist_observer import CHECKPOINT, WristObserver
from experiments.common.policy import EARLY, REFERENCE, Gains, WristPolicy
from experiments.feedback.touch import TouchPolicy


class TracedPolicy(WristPolicy):
    def __init__(self, gains):
        super().__init__(gains)
        self.trace = []

    def fraction(self, target, measured):
        action = super().fraction(target, measured)
        self.trace.append((target.copy(), measured.copy()))
        return action


def assess(job, path, gains, *, touch=False):
    log = load(path)
    np.testing.assert_array_equal(log['scene'], job['scene'])
    np.testing.assert_array_equal(log['disturbance'], job['disturbance'])
    observer = WristObserver(CHECKPOINT)
    np.testing.assert_array_equal(log['wrist_weights'], observer.weights)
    if (float(log['max_relief_mm']) != gains.cap_mm or float(log['wrist_intercept']) != observer.intercept
            or 'stream_active' not in log or len(log['actions']) != 1400):
        raise ValueError('Unexpected controller or incomplete trajectory')
    trace = path.with_suffix('.hand.npz')
    if trace.exists():
        with np.load(trace, allow_pickle=False) as data:
            targets, joints = data['target'], data['measured']
            np.testing.assert_array_equal(data['policy'], gains.vector())
            if touch != bool(data.get('tactile', False)):
                raise ValueError('Wrong tactile mode')
            if touch:
                samples, requests = data['cells_N'], data['requests']
                if samples.shape != (28000, 2, 33):
                    raise ValueError('Incomplete tactile trace')
        if targets.shape != joints.shape or targets.shape != (28000, 7):
            raise ValueError('Incomplete encoder trace')
        np.testing.assert_allclose(targets[19::20], log['actions'][:, 24:31], atol=1e-6)
        np.testing.assert_allclose(joints[::20], log['qpos_before'][:, 31:38], atol=1e-6)
        state, history = 0., []
        policy = TouchPolicy(iter(samples).__next__) if touch else WristPolicy(gains)
        for target, q in zip(targets, joints, strict=True):
            demand = gains.cap_mm*policy.fraction(target, q)
            state += (.022 if demand > state else .009)*(demand-state)
            history.append(state)
        np.testing.assert_allclose(history[19::20], log['relief_mm'], atol=1e-8, rtol=0.)
        if touch:
            np.testing.assert_allclose(policy.requests, requests, atol=1e-10, rtol=0.)
    elif gains != REFERENCE:
        raise ValueError('Missing candidate hand trace')
    try:
        result = dict(success=True, metrics=check(log))
    except ValueError as exc:
        result = dict(success=False, failure=str(exc), limits=limits(log))
    return dict(**result, hand_replay=trace.exists(), gains=asdict(gains), dose=float(log['dose'][-1]))


def simulate(job, path, gains, *, touch=False):
    from coforobo.policies.policy_warp import ManagerBasedRlEnv, configure, run
    from coforobo.policies.run_stream import create_actor
    from experiments.common.appearance import warp_camera
    if any(path.with_suffix(s).exists() for s in ('.npz', '.partial.npz', '.hand.npz', '.json')):
        raise FileExistsError(f'Preserve previous trial {path}')
    actor = create_actor('stream_v1')
    cfg = configure(actor, job['scene'], gains.cap_mm, str(CHECKPOINT))
    env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
    try:
        if touch:
            from experiments.common.dex3 import WarpSkin
            policy = TouchPolicy(WarpSkin(env.sim).read)
        else:
            policy = TracedPolicy(gains)
        env.action_manager.get_term('joint_pos').servo.observer = policy
        with warp_camera(env, job['scene']) as camera:
            try:
                run(env, actor, camera, 28., disturbance=job['disturbance'], dino=True,
                    output=path, stream='stream_v1', scene=job['scene'])
            finally:
                if policy.trace:
                    targets, measured = zip(*policy.trace)
                    record = policy.arrays() if touch else dict(target=targets, measured=measured,
                                                                 policy=gains.vector())
                    np.savez_compressed(path.with_suffix('.hand.npz'), **record)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('method', nargs='?', choices=('observer', 'early', 'cem', 'touch'))
    p.add_argument('--policy', type=Path)
    p.add_argument('--verify', action='store_true')
    p.add_argument('--init-seed', type=int, help='Create a new matched directory from the first pushed case')
    args = p.parse_args()
    if (args.method == 'cem') != bool(args.policy):
        p.error('Only cem requires --policy')
    manifest = args.directory/'condition.json'
    if args.init_seed is not None:
        if args.verify or args.method:
            p.error('Create the manifest separately using the root environment')
        from coforobo.night.warp_series import cases
        job = next(cases(args.init_seed, 1))
        args.directory.mkdir(parents=True, exist_ok=False)
        with manifest.open('x') as out:
            json.dump(job, out, indent=2, allow_nan=False)
        print(manifest)
        return
    if not args.method:
        p.error('Specify a controller or --init-seed')
    touch = args.method == 'touch'
    gains = Gains.load(args.policy) if args.policy else (REFERENCE if args.method == 'observer' else EARLY)
    path = args.directory/(args.method+'.npz')
    job = json.loads(manifest.read_text())
    if job['method'] != 'stream_v1' or job['disturbance'] is None:
        raise ValueError('Expected a pushed streaming trial')
    if not args.verify:
        simulate(job, path, gains, touch=touch)
    result = assess(job, path, gains, touch=touch)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
