"""Frozen Lite Any Stereo V2 (LAS2 S/M/L/H) stereo depth on Modal L4.

Input: frames.npz from experiments.probes.stereo_bench (rectified left/right
over the matching grid). Output: disparity over the output grid, dense and
left-right consistency masked. No fine-tuning on simulator depth.

    modal run experiments/probes/modal_apps/lite_stereo.py --frames .../frames.npz --sizes s,m,l,h
"""
import io
import sys
from pathlib import Path

import modal

app = modal.App('coforobo-stereo')
CU = 'https://download.pytorch.org/whl/cu124'
MAX_DISP = 192
image = (
    modal.Image.from_registry('nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04', add_python='3.11')
    .apt_install('git', 'wget', 'ca-certificates')
    .pip_install('torch==2.6.0', 'torchvision==0.21.0', index_url=CU)
    .pip_install('numpy<2', 'timm', 'scipy')
    .run_commands(
        'git clone https://github.com/TomTomTommi/LiteAnyStereo /opt/las',
        'cd /opt/las && mkdir -p checkpoints && for size in S M L H; do '
        'wget -q https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_${size}.pth '
        '-O checkpoints/LAS2_${size}.pth || exit 1; done',
    )
)


def load_las2(size):
    import torch
    sys.path.insert(0, '/opt/las')
    from core.models import build_model, load_model_weights
    model = build_model('las2', fnet_pretrained=False, model_size=size, max_disp=MAX_DISP)
    ckpt = torch.load(f'/opt/las/checkpoints/LAS2_{size.upper()}.pth', map_location='cpu')
    load_model_weights(model, ckpt, strict=True)
    model.cuda().eval()

    def run(a, b):
        from core.utils.utils import InputPadder
        x, y = [torch.as_tensor(v).cuda().float()[None].permute(0, 3, 1, 2) for v in (a, b)]
        padder = InputPadder(x.shape, divis_by=32)
        x, y = padder.pad(x, y)
        with torch.no_grad():
            d = model(x, y, max_disp=MAX_DISP, test_mode=True)
        return padder.unpad(d.float()).cpu().numpy().reshape(a.shape[:2])
    return run


@app.function(image=image, gpu='L4', timeout=3600)
def infer(frames: bytes, margin: int, size: str) -> bytes:
    import time

    import numpy as np
    run = load_las2(size)
    with np.load(io.BytesIO(frames)) as d:
        left, right = d['left'], d['right']
    dense, masked, times = [], [], []
    for a, b in zip(left, right):
        t = time.time()
        dl = run(a, b)
        times.append(time.time()-t)
        dr = run(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1]
        w = dl.shape[1]
        xs = np.arange(w)[None, :]-np.rint(np.maximum(dl, 0)).astype(int)
        back = np.take_along_axis(dr, xs.clip(0, w-1), axis=1)
        valid = (dl > 0) & (xs >= 0) & (abs(dl-back) <= 1.)
        dense.append(dl[:, margin:])
        masked.append(np.where(valid, dl, np.nan)[:, margin:])
    out = io.BytesIO()
    np.savez_compressed(out, dense=np.stack(dense).astype('f'), masked=np.stack(masked).astype('f'),
                        seconds=np.array(times))
    return out.getvalue()


@app.local_entrypoint()
def main(frames: str, margin: int = 128, sizes: str = 'm,l,h'):
    import numpy as np
    data = Path(frames).read_bytes()
    folder = Path(frames).parent
    for size in [s.strip().lower() for s in sizes.split(',') if s.strip()]:
        result = infer.remote(data, margin, size)
        prefix = f'las2_{size}'
        with np.load(io.BytesIO(result)) as d:
            for kind in ('dense', 'masked'):
                with (folder/f'{prefix}_{kind}.npz').open('xb') as f:
                    np.savez_compressed(f, disparity=d[kind])
            print(prefix, 'frames', len(d['dense']), 'median s/frame', float(np.median(d['seconds'][1:])))
