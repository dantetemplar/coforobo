"""Read-only L4 profiling of a real drive03 rollout and batched vision replay."""
from __future__ import annotations

import json
from pathlib import Path

import modal

from experiments.student.cloud import gpu


def profile_image(image=gpu):
    hub = Path.home()/'.cache/huggingface/hub'
    for repo, files in [('facebook--dinov3-vits16plus-pretrain-lvd1689m', ('config.json', 'model.safetensors')),
                        ('leggedrobotics--defm', ('defm_vit_s14.pth',))]:
        for file in files:
            local = next(hub.glob(f'models--{repo}/snapshots/*/{file}')).resolve() if modal.is_local() else file
            folder = '/weights/models/dinov3' if 'dinov3' in repo else '/weights/models'
            image = image.add_local_file(local, f'{folder}/{file}')
    return image


app = modal.App('coforobo-profile-stereo')


@app.function(image=profile_image(), gpu='L4', cpu=4, memory=12288, timeout=360, retries=0)
def measure(name: str, domain: dict, checkpoint: bytes, frames: int):
    import tempfile
    import time
    from collections import defaultdict
    from contextlib import ExitStack
    from unittest.mock import patch

    import cv2
    import mujoco as mj
    import numpy as np
    import torch

    from experiments.probes.modal_apps import bare_student as exporter
    exporter.setup()
    from coforobo.perception import stereo_rgbd as stereo
    from experiments.probes.stereo_inference import consistent_disparity
    from experiments.student import drive_fit, physical, vision

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    clock = time.perf_counter
    stats = defaultdict(list)
    sync = torch.cuda.synchronize

    def timed(key, fn, cuda=False):
        def call(*args, **kwargs):
            if cuda:
                sync()
            start = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                if cuda:
                    sync()
                stats[key].append((clock()-start)*1000)
        return call

    def report():
        return {key: dict(n=len(x), total_ms=sum(x), mean_ms=np.mean(x).item(),
                          p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)),
                          first_ms=x[0], warm_mean_ms=float(np.mean(x[1:])) if len(x)>1 else None)
                for key, x in stats.items()}

    def trace(stack, obj, attr, key, cuda=False):
        stack.enter_context(patch.object(obj, attr, timed(key, getattr(obj, attr), cuda)))

    timed('cuda_init', torch.cuda.init)()
    las = timed('las2_load', exporter.load_las2, True)()
    timed('vision_load', vision.models, True)()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'drive.pt'
        path.write_bytes(checkpoint)
        policy = timed('policy_load', drive_fit.load_model, True)(path)
    result = dict(episode=name, gpu=torch.cuda.get_device_name(), startup=report())
    stats.clear()
    pairs = []
    pair = stereo.Eyes.pair

    def capture(*args, **kwargs):
        images = pair(*args, **kwargs)
        pairs.append(images)
        return images

    with ExitStack() as stack:
        forward = vision._forward

        def encoder(fn, x):
            return timed(fn.__name__.lstrip('_'), forward, True)(fn, x)

        stack.enter_context(patch.object(vision, '_forward', encoder))
        trace(stack, policy, 'forward', 'policy', True)
        run = timed('las2_direction', las, True)
        run.stereo = timed('las2_stereo', las.stereo, True)
        class SensorRng:
            def __init__(self, rng):
                self.poisson = timed('shot_noise', rng.poisson)
                self.standard_normal = timed('read_noise', rng.standard_normal)

        develop = stereo.develop

        def sensor(window, analog, rng):
            return develop(window, analog, SensorRng(rng))

        with ExitStack() as live:
            live.enter_context(patch.object(stereo, 'develop', timed('develop', sensor)))
            trace(live, stereo, 'rectify', 'rectify')
            from coforobo.perception.stereo_torch import TensorSensor
            trace(live, TensorSensor, 'pair', 'sensor_gpu', True)
            live.enter_context(patch.object(exporter, 'load_las2', lambda: run))
            live.enter_context(patch.object(drive_fit, 'load_model', lambda _: policy))
            live.enter_context(patch.object(stereo.Eyes, 'pair', timed('stereo_pair', capture)))
            trace(live, stereo.Eyes, '_render', 'render_raw')
            trace(live, stereo.Eyes, '__init__', 'camera_init')
            trace(live, physical.DriveCell, 'step', 'simulation_step')
            for attr in ('mj_step1', 'mj_step2'):
                trace(live, mj, attr, attr)
            for attr in ('capture', '_las2_depth_batch', '_encode_rgb', 'decode_rgb', 'encode', 'history'):
                trace(live, physical, attr, attr)
            row = timed('rollout', physical.rollout)(domain, path, limit=frames*100, aligned=True)
        result.update(online=report(), ticks=row['elapsed_ms'], decisions=row['decisions'],
                      captured=len(pairs), audit_failure=row['failure'])
        g = stereo.Geometry()

        def replay():
            for i in range(0, len(pairs), 16):
                rgb, depth = [], []
                for j in range(i, min(i+16, len(pairs)), 4):
                    batch = np.stack(pairs[j:j+4])
                    left, right = batch[:, 0], batch[:, 1]
                    d, ok = timed('las2_both_and_mask', consistent_disparity)(run, left, right)
                    valid = ok & (d > 0)
                    mm = np.zeros_like(d, dtype=np.uint16)
                    mm[valid] = np.clip(np.rint(stereo.FOCAL*stereo.BASELINE*1000/d[valid]), 1, 65535).astype(np.uint16)
                    depth.extend(mm[:, :, g.margin:])
                    rgb.extend(physical.decode_rgb(physical._encode_rgb(x[:, g.margin:])) for x in left)
                timed('encode', vision.encode)(np.stack(rgb), np.stack(depth), g.describe())

        replay()  # warm up batch-specific kernels
        stats.clear()
        timed('replay', replay)()
        result['offline'] = report()
    return result


@app.local_entrypoint()
def main(name: str = 'ep0000_s17950000_l0_f0', frames: int = 32,
         checkpoint: str = 'out/student03/learn/dagger.pt', output: str = 'out/student03/profile.json'):
    if not 16 <= frames <= 256 or frames % 16:
        raise ValueError('Use a multiple of 16 frames from 16 to 256')
    source = Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/name/'result.json'
    result = measure.remote(name, json.loads(source.read_text())['domain'], Path(checkpoint).read_bytes(), frames)
    result['checkpoint'] = checkpoint
    result['requested_frames'] = frames
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    Path(output).write_text(json.dumps(result, indent=2))
    print(output, result['captured'], 'frames', result['ticks'], 'ticks')
