"""Evaluate learned H2 policies against the physical pickup referee, no teacher fallback."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import ROWS, COLS, capture, preview
from coforobo.policies.motor_policy import MotorPolicy
from coforobo.world.pickup import PickupCycle, SCENE
from coforobo.world.pickup_bc import place, scenes
from coforobo.world.robot import OUT
from coforobo.perception.stereo_model import StereoNet, CENTER, SCALE


class Referee:
    """Score the trial without supplying guard values, state or actions to the actor."""
    def __init__(self, cycle):
        self.cycle = cycle
        with np.load(OUT / 'policy_referee.npz') as data:
            self.ms, self.labels = data['ms'], data['phase']
        self.previous = None
        self.stable = 0.

    def check(self):
        minimum = {'grasp': .08, 'pickup': .10, 'seat': .15, 'push': .12, 'hold': 1.5}
        if self.previous and self.stable < minimum.get(self.previous, .001):
            raise CycleError(f'Failed {self.previous} at {self.cycle.data.time:.3f}s')

    def step(self, t, target):
        phase = self.labels[np.searchsorted(self.ms, t, side='right') - 1]
        if phase != self.previous:
            self.check()
            self.stable = 0.
            self.previous = phase
        valid = self.cycle.step(phase, target)
        self.stable = self.stable + self.cycle.dt if valid else 0.


def rollout(model, policy, perceive, fault=None, *, feedback=None, push=None):
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        return _run(model, policy, perceive, fault, feedback, push, renderer)


def _run(model, policy, perceive, fault, feedback, push, renderer):
    if model.opt.timestep != .001 or model.nu != len(policy.start):
        raise ValueError('Expected H2 at 1 kHz')
    target = np.zeros(model.nq)
    target[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = policy.start
    cycle = PickupCycle(model, {'initial': lambda _: target}, initial_path='initial')
    referee = Referee(cycle)
    frames, state = None, None
    progress = []
    if push is not None:
        start, fx, fy = push
        if not (1200 < start < 3200 and float(start).is_integer() and np.isfinite([fx, fy]).all()):
            raise ValueError('Invalid disturbance')
        wrench = cycle.data.xfrc_applied[model.body('basket').id, :2]
    while not policy.finished:
        observation = None
        pair = None
        if policy.needs_image or (feedback and policy.seen and feedback.needs_image):
            mj.mj_forward(model, cycle.data)
            pair = capture(renderer, cycle.data)
        if policy.needs_image:
            frames = pair
            if fault == 'blind':
                frames.rgb[1] = 0
            state = observation = perceive(frames.rgb)
        if feedback and (policy.seen or policy.needs_image):
            feedback.update(policy, pair, observation)
        actions, phase = policy.act(cycle.data.qpos[cycle.pos], observation)
        if fault == 'blocked':
            actions[:, 24:31] = policy.start[24:31]
        for action, t in zip(actions, phase):
            if push is not None:
                # Apply and clear the external wrench exactly once. Never
                # change passive object state or expose this event to the actor.
                step = len(cycle.trace['qpos'])
                if step == start:
                    wrench[:] = fx, fy
                elif step == start + 25:
                    wrench[:] = 0.
            target[cycle.pos] = action
            referee.step(t, target)
        progress.extend(phase)
    # Fixed evaluation window for settling, never wait on a privileged guard.
    # Let the arms settle after withdrawal and test the final 1.5 s of
    # continuous stillness (the same threshold as the original referee).
    for _ in range(1500):
        referee.step(policy.progress, target)
        progress.append(policy.progress)
    referee.check()
    if np.max(cycle.trace['travel']) > .008:
        raise CycleError('Exceeded button travel limit')
    if cycle.dose < 1 or referee.previous != 'hold':
        raise CycleError('Incomplete episode')
    return cycle, frames, CENTER + state * SCALE, progress


def evaluate(job):
    scene, save, fault = job
    model = mj.MjModel.from_xml_path(str(SCENE))
    place(model, scene[:3])
    model.body('grinder').pos[:2] += scene[3:]
    result = dict(scene=scene.tolist())
    try:
        policy = MotorPolicy(OUT / 'policy/motor_bc.npz')
        net = StereoNet(OUT / 'vision/stereo_net.npz')
        cycle, pair, estimate, progress = rollout(model, policy, net, fault)
    except (CycleError, ValueError) as error:
        return dict(**result, failure=str(error))
    log = {k: np.asarray(v) for k, v in cycle.trace.items()}
    if save:
        np.savez_compressed(OUT / 'policy/policy.npz', **log, dt=cycle.dt, controller='policy',
                            estimate=estimate, truth=scene, views=[preview(pair, estimate[:3])],
                            rgb=pair.rgb, progress=progress, grinder_xy=scene[3:])
    return dict(**result, errors_mm_deg=((estimate-scene)*[1000, 1000, 1, 1000, 1000]).tolist(),
                dose=cycle.dose, lift_mm=float((log['basket_xyz'][-1, 2]-cycle.floor_z)*1000),
                travel_mm=float(log['travel'].max()*1000), fork_n=float(log['fork_n'].max()),
                pad_n=float(log['pad_n'].max()), duration=cycle.data.time,
                hold_spread_mm=float(np.ptp(log['basket_xyz'][-1500:], axis=0).max()*1000))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test', type=int)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--seed', type=int, default=907)
    p.add_argument('--fault', choices=['blind', 'blocked'])
    p.add_argument('--scene', nargs=5, type=float, default=[.384, .057, 48, .004, -.003])
    args = p.parse_args()
    if args.test is None:
        result = evaluate((np.array(args.scene), not args.fault, args.fault))
        print(json.dumps(result, indent=2))
        if 'failure' in result:
            raise SystemExit(1)
    else:
        if args.test < 1 or args.workers < 1 or args.fault:
            p.error('Positive test counts only; no fault injection in benchmark')
        jobs = [(s, False, None) for s in scenes(args.test, args.seed)]
        results = []
        with ProcessPoolExecutor(args.workers) as pool:
            for result in pool.map(evaluate, jobs):
                print(result, flush=True)
                results.append(result)
        (OUT / 'policy' / f'policy_test_{args.seed}.json').write_text(json.dumps(results, indent=2))
        passed = sum('failure' not in r for r in results)
        print(f'Passed {passed}/{args.test}')
        if passed != args.test:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
