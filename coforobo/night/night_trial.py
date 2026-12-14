"""One reproducible physical test. Perturbations are known only to the environment."""
import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch

from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import ROWS, COLS
from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import scenes
from coforobo.policies.run_dino import episode
from coforobo.policies.run_feedback import cases


def condition(seed, index, suite):
    if not 0 <= index < 12:
        raise ValueError('case must be between 0 and 11')
    if suite == 'stationary':
        return scenes(12, seed)[index], None
    if suite != 'push':
        raise ValueError('Unknown suite')
    # Use the same distribution as run_feedback, keeping all pushes, no filtering on outcome.
    shifted = [(s, f) for _, s, f, mode, _ in cases(18, seed)
               if mode == 'ppo' and np.linalg.norm(f[1:]) > 0]
    return shifted[index]


def evaluate(method, seed, index, suite, output=None, *, camera_filter=None, servo_factory=None, cuda=False):
    t0 = time.monotonic()
    scene, push = condition(seed, index, suite)
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.body('grinder').pos[:2] += scene[3:]
    record = dict(method=method, seed=seed, index=index, suite=suite,
                  scene=scene.tolist(), push=push)
    actor = None
    if method != 'dino':
        from coforobo.policies.run_stream import create_actor
        actor = create_actor(method)
    if cuda:
        if actor is None:
            from coforobo.perception.dino_chunks import DinoChunks
            actor = DinoChunks()
        actor.encoder.accelerate()
        record['encoder'] = torch.cuda.get_device_name()
        record['cuda_graph'] = True
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        try:
            record.update(episode(model, renderer, scene, actor=actor, push=push,
                                  telemetry=record, save=output is not None, output=output,
                                  camera_filter=camera_filter, servo_factory=servo_factory))
        except (CycleError, ValueError) as error:
            record['failure'] = str(error)
    if actor is not None and hasattr(actor, 'diagnostics') and actor.log:
        diagnostics = actor.diagnostics()
        for name in ('stream_active', 'stream_locked'):
            samples = np.flatnonzero(diagnostics[name])
            record[name+'_ms'] = int(actor.decision_ms*samples[0]) if len(samples) else None
        record['max_confidence'] = float(diagnostics['stream_confidence'].max())
    record['wall_s'] = round(time.monotonic()-t0, 2)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method')
    parser.add_argument('suite', choices=['stationary', 'push'])
    parser.add_argument('seed', type=int)
    parser.add_argument('index', type=int)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--cuda', action='store_true', help='Accelerate only the frozen DINO encoder')
    parser.add_argument('--require-success', action='store_true', help='Exit 1 on episode failure')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
    row = evaluate(args.method, args.seed, args.index, args.suite, args.save, cuda=args.cuda)
    print(json.dumps(row, allow_nan=False))
    if args.require_success and 'failure' in row:
        raise SystemExit(1)
