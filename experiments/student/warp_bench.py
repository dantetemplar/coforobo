"""Read-only camera replay benchmark. Physics and live actions remain native MuJoCo."""
import io
import json
from pathlib import Path

import modal

from experiments.student.cloud import vision_base, vision_image
from experiments.student.profile_cloud import profile_image

app = modal.App('coforobo-warp-replay')
OUT = Path('out/student03/warp')
SOURCE = Path('out/contact_rl/bare_dataset_single_100_meta/episodes/ep0000_s17950000_l0_f0/result.json')
WEIGHTS = Path('out/student08/bc.pt')


@app.function(image=profile_image(), gpu='L4', cpu=2, memory=10240, timeout=300, retries=0)
def record(domain, weights):
    import tempfile
    from unittest.mock import patch

    import cv2
    import numpy as np
    import torch

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from experiments.student import physical
    cv2.setNumThreads(1)
    frames = []
    capture = physical.capture

    def observe(cell, eyes, las, tick, *, dense):
        if cell.dose != 0:
            raise ValueError('This benchmark only covers the empty-basket prefix')
        frames.append(cell.data.qpos.copy())
        return capture(cell, eyes, las, tick, dense=dense)

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)/'model.pt'
        checkpoint.write_bytes(weights)
        trace = Path(tmp)/'trace.pt'
        with patch.object(physical, 'capture', observe):
            row = physical.rollout(domain, checkpoint, trace, limit=6400, dense=True)
        log = torch.load(trace, weights_only=True, map_location='cpu')
    n = len(log['vision'])
    print('Recorded', n, 'exposures;', row['failure'])
    buf = io.BytesIO()
    np.savez(buf, q=np.stack(frames[:n]), sensors=log['sensors'].numpy(), vision=log['vision'].numpy())
    return buf.getvalue()


warp_image = profile_image(vision_image(vision_base.pip_install('mujoco-warp==4.1.0','warp-lang==1.20.1')))


@app.function(image=warp_image, gpu='L4', cpu=2, memory=14336, timeout=600, retries=0)
def test_render(domain, data, weights, smoke):
    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from experiments.student.warp_runner import benchmark
    return benchmark(domain, data, weights, smoke)


@app.local_entrypoint()
def main(action: str='record'):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'trace.npz'
    domain = json.loads(SOURCE.read_text())['domain']
    if action=='record':
        path.write_bytes(record.remote(domain, WEIGHTS.read_bytes()))
        print(path, path.stat().st_size)
        return
    if action not in ('smoke','bench'):
        raise ValueError(action)
    result = test_render.remote(domain,path.read_bytes(),WEIGHTS.read_bytes(),action=='smoke')
    (OUT/(action+'.json')).write_text(json.dumps(result, indent=2,allow_nan=False))
    print(json.dumps(result, indent=2))
