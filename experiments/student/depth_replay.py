"""Offline sensitivity of a fixed Dense08 policy. Never feed synthetic frames to the plant."""
import io
import json
from pathlib import Path

import modal

from experiments.student.profile_cloud import profile_image

app = modal.App('coforobo-depth-replay')


@app.function(image=profile_image(), gpu='L4', cpu=2, memory=10240, timeout=300, retries=0)
def replay(domain, weights, frames):
    import tempfile
    import time
    from copy import copy
    from unittest.mock import patch

    import cv2
    import numpy as np
    import torch

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from coforobo.perception.stereo_rgbd import Eyes
    from coforobo.policy.dense_student import load_dense
    from coforobo.policy.visual_student import JOINTS
    from experiments.student import physical
    from experiments.student.fit import history_indices
    from experiments.student.synthetic_depth import SyntheticCamera, visible_batch
    from experiments.student.vision import encode

    cv2.setNumThreads(1)
    capture = physical.capture
    states, times = [], []
    model = None

    def observe(cell, eyes, las, tick, *, dense):
        nonlocal model
        if model is None:
            model = copy(eyes.model)
        particles = cell.powder.particles()
        states.append((cell.data.qpos.copy(), cell.powder.surface().copy(), cell.dose, tick,
                       None if particles is None else particles.copy()))
        start = time.perf_counter()
        image = capture(cell, eyes, las, tick, dense=dense)
        times.append(time.perf_counter()-start)
        return image

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)/'student.pt'
        checkpoint.write_bytes(weights)
        trace = Path(tmp)/'trace.pt'
        with patch.object(physical, 'capture', observe):
            row = physical.rollout(domain, checkpoint, trace, limit=frames*100, dense=True)
        log = torch.load(trace, weights_only=True, map_location='cpu')
    policy = load_dense(io.BytesIO(weights))
    n = len(log['vision'])
    eyes = Eyes(model)
    try:
        camera = SyntheticCamera(eyes)
        camera.frame(*states[0])
        start = time.perf_counter()
        rgb, z = zip(*(camera.frame(*state) for state in states[:n]))
        rgb, z = np.stack(rgb), np.stack(z)
        render_ms = (time.perf_counter()-start)*1000/n
    finally:
        eyes.close()

    @torch.inference_mode()
    def evaluate():
        base = log['vision'].cuda()
        sensors = log['sensors'].cuda()
        h = history_indices(torch.zeros(n,dtype=torch.long)).cuda()
        motors = policy.motor_tokens(sensors)[h]

        def predictions(x):
            images = policy.image_tokens(x)
            return torch.cat([policy.decode(images[i], m) for i,m in zip(h.split(16), motors.split(16), strict=True)])[:,4,JOINTS]

        def features(depth):
            return torch.cat([encode(rgb[i:i+16],depth[i:i+16],camera.geometry,dense=True)
                              for i in range(0,n,16)]).cuda()

        ref = predictions(base)
        report = dict(frames=n, simulated_ms=row['elapsed_ms'], stop=row['failure'],
                      live_capture_ms=float(np.mean(times[1:])*1000), clean_render_ms=render_ms,
                      mean_abs_command_mrad=ref.abs().mean().item()*1000)
        clean = features(z)
        torch.cuda.synchronize()
        start = time.perf_counter()
        geom = features(visible_batch(z, camera.geometry))
        torch.cuda.synchronize()
        report['synthetic_capture_ms'] = render_ms+(time.perf_counter()-start)*1000/n
        # Like-for-like latency, not batched throughput against single-frame LAS2.
        start = time.perf_counter()
        for i in range(n):
            encode(rgb[i:i+1], visible_batch(z[i:i+1], camera.geometry), camera.geometry, dense=True)
        torch.cuda.synchronize()
        report['synthetic_single_ms'] = render_ms+(time.perf_counter()-start)*1000/n
        for key, x in [('rgb_only', torch.cat((clean[:,:,:384],base[:,:,384:]),-1)),
                       ('clean_depth_only', torch.cat((base[:,:,:384],clean[:,:,384:]),-1)),
                       ('geo_depth_only', torch.cat((base[:,:,:384],geom[:,:,384:]),-1)),
                       ('clean_both',clean), ('geo_both',geom)]:
            diff = (predictions(x)-ref).abs()*1000
            report[key] = dict(mae_mrad=diff.mean().item(), p95_mrad=torch.quantile(diff,.95).item(),
                               max_mrad=diff.max().item())
        return report
    return evaluate()


@app.local_entrypoint()
def main(frames: int=32, output: str='out/student03/depth_replay.json'):
    if not 16 <= frames <= 96:
        raise ValueError('Expected 16..96 frames')
    source = Path('out/contact_rl/bare_dataset_single_100_meta/episodes/ep0000_s17950000_l0_f0/result.json')
    report = replay.remote(json.loads(source.read_text())['domain'],Path('out/student08/bc.pt').read_bytes(),frames)
    Path(output).parent.mkdir(exist_ok=True,parents=True)
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)
