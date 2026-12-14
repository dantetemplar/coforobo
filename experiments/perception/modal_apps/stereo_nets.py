"""Stage 0: frozen pretrained stereo matchers on Modal GPUs (inference only).

Input: frames.npz of experiments.perception.stereo_bench (rectified left/right over the
matching grid). Output: disparity over the output grid, both raw (dense) and
with a left-right consistency mask. No fine-tuning on simulator depth.

    modal run experiments/perception/modal_apps/stereo_nets.py --frames out/.../frames.npz --method fs_vitl
"""
import io
import sys
from pathlib import Path

import modal

app = modal.App('coforobo-stereo')
CU = 'https://download.pytorch.org/whl/cu121'
image = (
    modal.Image.from_registry('nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04', add_python='3.11')
    .apt_install('git', 'wget', 'unzip', 'libgl1', 'libglib2.0-0', 'libegl1', 'libgomp1', 'libusb-1.0-0', 'libbullet-dev')
    .pip_install('torch==2.4.1', 'torchvision==0.19.1', index_url=CU)
    .pip_install('xformers==0.0.28.post1', index_url=CU)
    .pip_install('numpy<2', 'opt_einsum', 'timm==1.0.9', 'omegaconf', 'einops', 'scipy', 'opencv-python-headless', 'imageio',
                 'scikit-image', 'gdown', 'matplotlib', 'tqdm', 'trimesh', 'pyyaml', 'joblib', 'pandas', 'imgaug', 'albumentations', 'ruamel.yaml', 'transformations', 'nodejs-wheel', 'open3d', 'scikit-learn')
    .run_commands(
        'git clone https://github.com/NVlabs/FoundationStereo /opt/fs',
        'sed -i "s/pretrained=True/pretrained=False/g" /opt/fs/core/extractor.py && grep -c pretrained=False /opt/fs/core/extractor.py',
        'git clone https://github.com/princeton-vl/RAFT-Stereo /opt/raft',
        'cd /opt/raft && bash download_models.sh && ls models',
        'cd /opt/fs && mkdir -p pretrained_models && '
        'gdown --folder https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf -O pretrained_models '
        '&& find pretrained_models -maxdepth 2')
)


def load_fs(name):
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, '/opt/fs')
    from core.foundation_stereo import FoundationStereo
    folder = next(Path('/opt/fs/pretrained_models').rglob(name))
    cfg = OmegaConf.load(folder/'cfg.yaml')
    if 'vit_size' not in cfg:
        cfg['vit_size'] = 'vitl'
    cfg['valid_iters'] = 32
    cfg['hiera'] = 0
    model = FoundationStereo(cfg)
    model.load_state_dict(torch.load(folder/'model_best_bp2.pth', map_location='cpu')['model'])
    model.cuda().eval()

    def run(a, b):
        from core.utils.utils import InputPadder
        x, y = [torch.as_tensor(v).cuda().float()[None].permute(0, 3, 1, 2) for v in (a, b)]
        padder = InputPadder(x.shape, divis_by=32, force_square=False)
        x, y = padder.pad(x, y)
        with torch.no_grad(), torch.autocast('cuda'):
            d = model.forward(x, y, iters=32, test_mode=True)
        return padder.unpad(d.float()).cpu().numpy().reshape(a.shape[:2])
    return run


def load_raft(name):
    import argparse
    import torch
    sys.path.insert(0, '/opt/raft/core')
    sys.path.insert(0, '/opt/raft')
    from raft_stereo import RAFTStereo
    from utils.utils import InputPadder
    args = argparse.Namespace(hidden_dims=[128]*3, corr_implementation='reg', shared_backbone=False, corr_levels=4,
                              corr_radius=4, n_downsample=2, context_norm='batch', slow_fast_gru=False,
                              n_gru_layers=3, mixed_precision=True)
    model = torch.nn.DataParallel(RAFTStereo(args))
    model.load_state_dict(torch.load(f'/opt/raft/models/{name}.pth', map_location='cpu'), strict=True) if name=='raftstereo-middlebury' else load_state_dict(torch.load(f'/opt/raft/models/{name}.pth', map_location='cpu'))
    model = model.module.cuda().eval()

    def run(a, b):
        x, y = [torch.as_tensor(v).cuda().float()[None].permute(0, 3, 1, 2) for v in (a, b)]
        padder = InputPadder(x.shape, divis_by=32)
        x, y = padder.pad(x, y)
        with torch.no_grad():
            _, flow = model(x, y, iters=32, test_mode=True)
        return -padder.unpad(flow).float().cpu().numpy().reshape(a.shape[:2])
    return run


METHODS = {'fs_vitl': (load_fs, '23-51-11'), 'fs_vits': (load_fs, '11-33-40'),
           'raft_middlebury': (load_raft, 'raftstereo-middlebury'), 'raft_realtime': (load_raft, 'raftstereo-realtime')}


@app.function(image=image, gpu='L4', timeout=3600)
def infer(method: str, frames: bytes, margin: int) -> bytes:
    import time
    import numpy as np
    loader, name = METHODS[method]
    run = loader(name)
    with np.load(io.BytesIO(frames)) as d:
        left, right = d['left'], d['right']
    dense, masked, times = [], [], []
    for a, b in zip(left, right):
        t = time.time()
        dl = run(a, b)
        times.append(time.time()-t)
        dr = run(b[:, ::-1].copy(), a[:, ::-1].copy())[:, ::-1]  # right-eye disparity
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
def main(frames: str, method: str, margin: int = 128):
    import numpy as np
    data = Path(frames).read_bytes()
    result = infer.remote(method, data, margin)
    folder = Path(frames).parent
    with np.load(io.BytesIO(result)) as d:
        for kind in ('dense', 'masked'):
            with (folder/f'{method}_{kind}.npz').open('xb') as f:
                np.savez_compressed(f, disparity=d[kind])
        print(method, 'frames', len(d['dense']), 'median s/frame', float(np.median(d['seconds'][1:])))
