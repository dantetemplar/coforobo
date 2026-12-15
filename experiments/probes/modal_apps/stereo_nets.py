"""Frozen Fast-FoundationStereo (23-36-37) stereo depth on Modal L4.

Input: frames.npz from experiments.probes.stereo_bench (rectified left/right
over the matching grid). Output: disparity over the output grid, dense and
left-right consistency masked. No fine-tuning on simulator depth.

    modal run experiments/probes/modal_apps/stereo_nets.py --frames .../frames.npz
"""
import io
import sys
from pathlib import Path

import modal

app = modal.App('coforobo-stereo')
CU = 'https://download.pytorch.org/whl/cu124'
DEFAULT_CHECKPOINT = '23-36-37'
DEFAULT_ITERS = 8
image = (
    modal.Image.from_registry('nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04', add_python='3.11')
    .apt_install('build-essential', 'git', 'wget', 'unzip', 'libgl1', 'libglib2.0-0', 'libegl1', 'libgomp1', 'libusb-1.0-0')
    .pip_install('torch==2.6.0', 'torchvision==0.21.0', index_url=CU)
    .pip_install('xformers==0.0.29.post3', index_url=CU)
    .pip_install('numpy<2', 'timm', 'omegaconf', 'einops', 'scipy', 'opencv-contrib-python-headless',
                 'imageio', 'pyyaml', 'scikit-image', 'matplotlib', 'tqdm', 'gdown')
    .run_commands(
        'git clone https://github.com/NVlabs/Fast-FoundationStereo /opt/ffs',
        'cd /opt/ffs && mkdir -p weights/23-36-37 weights/15-44-51 && '
        'gdown 1W1V1H64l9bAi97boEQQ2ueNzzGmSMz-E -O weights/23-36-37/model_best_bp2_serialize.pth && '
        'gdown 1GDBRYL-ZaLpXEtWfGFRJvkBc_2sywjgj -O weights/23-36-37/cfg.yaml && '
        'gdown 1DF4Yn0tQcE0pXEVNWjcFnhmstUVnVue4 -O weights/15-44-51/model_best_bp2_serialize.pth && '
        'gdown 1xO-AGjoovCP2NyPDuMz-4BYs8Ncq4NFW -O weights/15-44-51/cfg.yaml',
    )
)


def load_ffs(iters, checkpoint):
    import torch
    sys.path.insert(0, '/opt/ffs')
    folders = sorted(Path('/opt/ffs/weights').rglob(checkpoint))
    if not folders:
        raise FileNotFoundError(f'No {checkpoint} checkpoint under /opt/ffs/weights')
    folder = folders[0]
    model = torch.load(folder/'model_best_bp2_serialize.pth', map_location='cpu', weights_only=False)
    model.args.valid_iters = iters
    model.args.max_disp = 192
    if 'normalize' not in model.args:
        model.args.normalize = True
    model.cuda().eval()

    def run(a, b):
        from core.utils.utils import InputPadder
        x, y = [torch.as_tensor(v).cuda().float()[None].permute(0, 3, 1, 2) for v in (a, b)]
        padder = InputPadder(x.shape, divis_by=32, force_square=False)
        x, y = padder.pad(x, y)
        with torch.no_grad():
            d = model.forward(x, y, iters=iters, test_mode=True, optimize_build_volume='pytorch1')
        return padder.unpad(d.float()).cpu().numpy().reshape(a.shape[:2])
    return run


@app.function(image=image, gpu='L4', timeout=3600)
def infer(frames: bytes, margin: int, iters: int, checkpoint: str) -> bytes:
    import time

    import numpy as np
    run = load_ffs(iters, checkpoint)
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
def main(frames: str, margin: int = 128, iters: int = DEFAULT_ITERS, checkpoint: str = DEFAULT_CHECKPOINT):
    import numpy as np
    data = Path(frames).read_bytes()
    result = infer.remote(data, margin, iters, checkpoint)
    folder = Path(frames).parent
    prefix = f'ffs_{checkpoint.replace("-", "_")}_{iters}it'
    with np.load(io.BytesIO(result)) as d:
        for kind in ('dense', 'masked'):
            with (folder/f'{prefix}_{kind}.npz').open('xb') as f:
                np.savez_compressed(f, disparity=d[kind])
        print(prefix, 'frames', len(d['dense']), 'median s/frame', float(np.median(d['seconds'][1:])))
