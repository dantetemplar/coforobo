"""Decision latency on an archived demo, excluding rendering, loading and physics."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from coforobo.perception.dino_encoder import OUT
from coforobo.policies.latency_stats import summarize
from coforobo.policies.run_stream import create_actor

NIGHT = OUT / 'night'


def measure(archive, repeats, *, cuda=False):
    with np.load(archive, allow_pickle=False) as data:
        images = data['rgb']
        times = data['image_ms']
        joints = data['qpos'][:, 7:52].copy()
        expected = data['stream_code']
        keys = data['attention']
        expected_active = data['stream_active']
        expected_locked = data['stream_locked']
    samples = {'dino': [], 'residual': [], 'decode': []}
    max_error = 0.
    reference, cpu_times = [], []
    worst_rad, squared_rad, total = 0., 0., 0
    for run in range(-1 if cuda else 0, repeats):
        actor = create_actor('stream_v1')
        if cuda and run >= 0:
            actor.encoder.accelerate()
        # Warm the DINO and CNN kernels without touching recurrent state or
        # recording artificial decisions. Profile the real online order below.
        with torch.no_grad():
            actor.encoder(images[:1, :, 200:344, 164:340])
            actor.net(torch.zeros(1, 1, 2, 32, 40), torch.zeros(1, 1, 45), torch.zeros(1, 4))
        k = 0
        for i in range(0, len(joints), actor.decision_ms):
            image = None
            kind = 'dino' if actor.offset == 0 else ('residual' if actor.needs_image else 'decode')
            if actor.needs_image:
                if k >= len(images) or times[k] != i:
                    raise RuntimeError(f'Unexpected image request at {i} ms')
                image = images[k]
                k += 1
            before = time.perf_counter_ns()
            commands, weights, _ = actor.act(image, joints[i])
            elapsed = (time.perf_counter_ns() - before)*1e-6
            if run < 0:
                reference.append(commands.copy())
                if kind == 'dino':
                    cpu_times.append(elapsed)
            else:
                samples[kind].append(elapsed)
                if cuda:
                    difference = commands - reference[i//actor.decision_ms]
                    worst_rad = max(worst_rad, float(abs(difference).max()))
                    squared_rad += float(np.square(difference).sum())
                    total += commands.size
            if weights.argmax() != keys[i//actor.decision_ms].argmax():
                raise RuntimeError('Action choice changed')
            for q in joints[i:i+len(commands)]:
                actor.remember(q)
        diagnostics = actor.diagnostics()
        np.testing.assert_array_equal(diagnostics['stream_active'], expected_active)
        np.testing.assert_array_equal(diagnostics['stream_locked'], expected_locked)
        codes = diagnostics['stream_code']
        max_error = max(max_error, float(np.max(np.abs(codes-expected))))
        if k != len(times) or (not cuda and max_error > 1e-5):
            raise RuntimeError('Does not reproduce the archived actor')
    period = actor.decision_ms
    extra = {}
    if cuda:
        rms = float(np.sqrt(squared_rad/total))
        # GPU numerics are not bit-identical. Bound their effect on the
        # commanded joints and require identical keys, gates and input times.
        if not (worst_rad < .01 and rms < .001):
            raise ValueError(f'Excess CUDA drift (rad): peak {worst_rad}, RMS {rms}')
        extra = dict(device=torch.cuda.get_device_name(), gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                     cpu_dino=summarize(cpu_times, period), cpu_dino_ms=cpu_times,
                     max_action_delta_rad=worst_rad, rms_action_delta_rad=rms)
    return dict(**extra, archive=archive.name, repeats=repeats, decision_ms=period,
                torch_threads=torch.get_num_threads(), torch_version=str(torch.__version__),
                max_code_error=max_error, exclusions=['I/O', 'camera', 'physics', 'servo', 'history append'],
                measured={k: summarize(v, period) for k, v in samples.items()},
                raw_ms=samples)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=NIGHT / 'demo_v1.npz')
    p.add_argument('--output', type=Path)
    p.add_argument('--cuda', action='store_true', help='Compare CPU to a CUDA graph on the same frames')
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('Positive repeat count required')
    torch.set_num_threads(1)
    result = measure(args.archive, args.repeats, cuda=args.cuda)
    output = args.output or OUT / ('cuda_latency.json' if args.cuda else 'cpu_latency.json')
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result['measured'])
