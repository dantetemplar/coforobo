"""Physical H2 evaluation. The referee sees the simulator; DinoChunks sees RGB and encoders."""
import argparse
import json

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_chunks import CHUNK, DinoChunks
from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import ROWS, COLS
from coforobo.world.pickup import PickupCycle, SCENE
from coforobo.world.pickup_bc import place, scenes
from coforobo.world.robot import OUT
from coforobo.policies.run_policy import Referee


def stereo(renderer, data):
    rgb = []
    for name in ('head_left', 'head_right'):
        renderer.update_scene(data, camera=name)
        rgb.append(renderer.render())
    return np.stack(rgb)


def episode(model, renderer, scene, *, save=False, ablation=None, verbose=False,
            actor=None, push=None, output=None, telemetry=None, camera_filter=None,
            referee_type=Referee, servo_factory=None):
    place(model, scene[:3])
    actor = DinoChunks() if actor is None else actor
    period = getattr(actor, 'decision_ms', CHUNK)
    if model.opt.timestep != .001 or period <= 0:
        raise ValueError('Expected positive action windows and 1 kHz physics')
    target = np.zeros(model.nq)
    target[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = actor.start
    cycle = PickupCycle(model, {'init': lambda _: target}, initial_path='init')
    if servo_factory is not None:
        cycle.servo = servo_factory(model)
    judge = referee_type(cycle)
    images, image_ms, attention, novelty = [], [], [], []
    # Fixed evaluation budget. No timestamps, score, phase, references or
    # success guards are passed into the actor. Feedback is at chunk boundaries.
    if push is not None:
        ms, fx, fy = push
        if not (1200 < ms < 3200 and float(ms).is_integer() and np.isfinite([fx, fy]).all()):
            raise ValueError('Invalid disturbance')
        wrench = cycle.data.xfrc_applied[model.body('basket').id, :2]
    for start in range(0, 28200, period):
        mj.mj_forward(model, cycle.data)
        rgb = None
        if getattr(actor, 'needs_image', True):
            rgb = stereo(renderer, cycle.data)
            if camera_filter is not None:
                # Time only keys the sensor noise, never the actor. Two policies
                # get the same noise field even if one skipped earlier images.
                rgb = camera_filter(rgb, start)
            if ablation is not None:
                rgb = ablation(rgb)
            image_ms.append(start)
            if save:
                images.append(rgb)
        chunk, weights, score = actor.act(rgb, cycle.data.qpos[cycle.pos])
        if chunk.shape != (period, model.nu):
            raise ValueError('Action window shape mismatch')
        attention.append(weights)
        novelty.append(score)
        if verbose:
            print('input', start, 'novelty', round(score, 6), 'key', weights.argmax(),
                  'peak', round(weights.max(), 3), 'jump', round(abs(chunk[0]-cycle.prev).max(), 5),
                  'visual', actor.memory.round(3), flush=True)
        if abs(chunk[0]-cycle.prev).max() > .025:
            raise CycleError(f'Discontinuous action at {start} ms')
        for i, action in enumerate(chunk[:28200-start]):
            actor.remember(cycle.data.qpos[cycle.pos])
            target[cycle.pos] = action
            if push is not None:
                if start+i == ms:
                    wrench[:] = fx, fy
                elif start+i == ms+25:
                    wrench[:] = 0.
            if telemetry is not None:
                telemetry['elapsed_ms'] = start+i
                if start+i == 3700:
                    xy = cycle.data.joint('portafilter').qpos[:2]
                    telemetry['shift_mm'] = float(1000*np.linalg.norm(xy-scene[:2]))
            judge.step(start+i, target)
    judge.check()
    if cycle.dose < 1 or max(cycle.trace['travel']) > .008:
        raise CycleError('Dose or button travel failed')
    log = {k: np.asarray(v) for k, v in cycle.trace.items()}
    if save:
        extra = {} if push is None else {'disturbance': np.array(push)}
        if hasattr(actor, 'diagnostics'):
            extra.update(actor.diagnostics())
        if telemetry is not None and telemetry.get('cuda_graph'):
            extra.update(cuda_graph=True, encoder_device=telemetry['encoder'])
        np.savez_compressed(output or OUT / 'dino_run.npz', **log, dt=cycle.dt, controller='dino',
                            rgb=images, image_ms=image_ms, attention=attention, novelty=novelty, truth=scene,
                            grinder_xy=scene[3:], chunk_ms=period, **extra)
    return dict(observations=len(image_ms), dose=cycle.dose,
                lift_mm=float((log['basket_xyz'][-1, 2]-cycle.floor_z)*1000),
                travel_mm=float(log['travel'].max()*1000), fork_n=float(log['fork_n'].max()),
                hold_spread_mm=float(np.ptp(log['basket_xyz'][-1500:], axis=0).max()*1000))


def evaluate(cases, *, save=False, ablation=None, verbose=False):
    model = mj.MjModel.from_xml_path(str(SCENE))
    grinder = model.body('grinder').pos[:2].copy()
    results = []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for scene in cases:
            model.body('grinder').pos[:2] = grinder + scene[3:]
            row = dict(scene=scene.tolist())
            try:
                row.update(episode(model, renderer, scene, save=save, ablation=ablation, verbose=verbose))
            except (CycleError, ValueError) as error:
                row['failure'] = str(error)
            results.append(row)
            print(row, flush=True)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test', type=int)
    p.add_argument('--seed', type=int, default=6641)
    p.add_argument('--scene', nargs=5, type=float, default=[.384, .057, 48, .004, -.003])
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--swap', action='store_true', help='Counterfactual: substitute another run’s frames')
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.test is not None and args.test < 1:
        p.error('Positive test count required')
    batch = scenes(args.test, args.seed) if args.test else [np.array(args.scene)]
    alternative = None
    if args.swap:
        if args.test:
            p.error('Use --swap with one scene')
        with np.load(OUT / 'dino_run.npz') as data:
            if np.allclose(data['truth'], batch[0]):
                p.error('Choose a scene different from the recorded demo')
            frames = iter(data['rgb'])
        def alternative(_):
            return next(frames)
    results = evaluate(batch, save=not args.test and not args.swap, ablation=alternative, verbose=args.verbose)
    if args.test:
        (OUT / 'dino' / f'dino_test_{args.seed}.json').write_text(json.dumps(results, indent=2))
    if any('failure' in row for row in results):
        raise SystemExit(1)
