"""Deploy once per workspace: PYTHONPATH=. modal deploy experiments/probes/modal_apps/las2.py"""
import sys
from functools import lru_cache

import modal

from experiments.probes.stereo_inference import APP

app = modal.App(APP)
CU = 'https://download.pytorch.org/whl/cu124'
MAX_DISP = 192

base_image = (
    modal.Image.from_registry('nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04', add_python='3.12')
    .apt_install('git', 'wget', 'ca-certificates', 'libgl1', 'libglib2.0-0', 'libosmesa6', 'libegl1')
    .pip_install('torch==2.6.0', 'torchvision==0.21.0', index_url=CU)
    .pip_install('numpy==2.2.6', 'scipy==1.15.3', 'mujoco==4.1.0', 'trimesh==4.6.10',
                 'opencv-python-headless==4.11.0.86', 'pillow', 'timm', 'av', 'pyarrow')
    .run_commands(
        'git clone --depth 1 https://github.com/TomTomTommi/LiteAnyStereo /opt/las',
        'cd /opt/las && mkdir -p checkpoints && wget -q '
        'https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_H.pth '
        '-O checkpoints/LAS2_H.pth',
    )
    .env({
        'PYTHONPATH': '/app:/app/h2/src',
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl',
        'COFOROBO_ROBOT': 'h2',
    })
    .apt_install('gcc', 'libc6-dev')
)

@lru_cache(maxsize=1)
def load_las2(size: str = 'H'):
    import torch

    sys.path.insert(0, '/opt/las')
    from core.models import build_model, load_model_weights

    model = build_model('las2', fnet_pretrained=False, model_size=size, max_disp=MAX_DISP)
    ckpt = torch.load(f'/opt/las/checkpoints/LAS2_{size.upper()}.pth', map_location='cpu')
    load_model_weights(model, ckpt, strict=True)
    model.cuda().eval()

    def predict(x, y):
        from core.utils.utils import InputPadder
        padder = InputPadder(x.shape, divis_by=32)
        x, y = padder.pad(x, y)
        with torch.no_grad():
            d = model(x, y, max_disp=MAX_DISP, test_mode=True)
        out = padder.unpad(d.float())
        return out[:, 0] if out.ndim == 4 and out.shape[1] == 1 else out

    def upload(a):
        # Avoid copying the unused eye when an input is a strided batch view.
        return torch.as_tensor(a).cuda().float().permute(0, 3, 1, 2)

    def run(a, b):
        single = a.ndim == 3
        x, y = (upload(v[None] if single else v) for v in (a, b))
        out = predict(x, y).cpu().numpy()
        return out[0] if single else out

    @torch.inference_mode()
    def stereo(a, b):
        x, y = upload(a), upload(b)
        dl = predict(x, y)
        dr = predict(y.flip(-1), x.flip(-1)).flip(-1)
        xs = torch.arange(dl.shape[-1], device=dl.device) - dl.clamp_min(0).round().long()
        back = dr.gather(2, xs.clamp(0, dl.shape[-1]-1))
        valid = (dl > 0) & (xs >= 0) & ((dl-back).abs() <= 1.)
        result = dl.masked_fill(~valid, 0).cpu().numpy()
        return result, result > 0

    run.stereo = stereo
    run.batch = True
    return run


@app.function(image=base_image.add_local_python_source('experiments.probes.stereo_inference'),
              gpu='L4', cpu=2, memory=6144, min_containers=0, max_containers=2,
              scaledown_window=15, timeout=180, retries=0)
@modal.batched(max_batch_size=4, wait_ms=15)
def disparity(pairs: list[bytes]) -> list[bytes]:
    """One lossless stereo pair in, one float32 disparity map out (zero = invalid)."""
    from experiments.probes.stereo_inference import infer_requests
    return infer_requests(pairs, load_las2())
