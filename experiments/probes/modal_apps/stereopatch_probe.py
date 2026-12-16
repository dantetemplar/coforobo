"""Run the StereoPatch visual probe on Modal L4 with the same script as local.

Volumes keep the probe2 frames, LAS2-H depth and frozen encoder weights once;
both local and Modal runs use the identical probe_stereopatch.py driver.

    modal run experiments/probes/modal_apps/stereopatch_probe.py --action upload
    modal run experiments/probes/modal_apps/stereopatch_probe.py --action run
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App('coforobo-stereopatch')
volume = modal.Volume.from_name('coforobo-stereopatch', create_if_missing=True)
CU = 'https://download.pytorch.org/whl/cu124'
image = (
    modal.Image.from_registry('nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04', add_python='3.11')
    .pip_install('torch==2.6.0', 'torchvision==0.21.0', index_url=CU)
    .pip_install('numpy==1.26.4', 'transformers==5.27.1', 'defm==1.1.0')
    .add_local_file('coforobo/perception/stereopatch.py', '/app/stereopatch.py', copy=True)
    .add_local_file('experiments/probes/probe_stereopatch.py', '/app/probe_stereopatch.py', copy=True)
)


@app.function(image=image, gpu='L4', timeout=3600, volumes={'/data': volume})
def probe(folder: str, depth_file: str, epochs: int, batch_size: int, seed: int,
          width: int, height: int, rgb_only: bool) -> str:
    import sys

    sys.path.insert(0, '/app')
    import probe_stereopatch

    report = probe_stereopatch.train_and_evaluate(
        Path(folder), depth_file, Path('/tmp/result.json'), epochs=epochs, seed=seed,
        width=width, height=height, batch_size=batch_size, rgb_only=rgb_only,
        dino_path='/data/models/dinov3', defm_path='/data/models/defm_vit_s14.pth',
        cache_path=None, refresh=False, progress=True)
    return json.dumps(report, indent=2, ensure_ascii=False)


@app.function(image=image, gpu='L4', timeout=600, volumes={'/data': volume})
def bench() -> str:
    import sys
    import time

    import torch
    from transformers import AutoModel

    sys.path.insert(0, '/app')
    from defm.model_factory import create_defm_model
    from stereopatch import Grid, StereoPatch

    device = 'cuda'
    grid = Grid(22, 28)
    fusion = StereoPatch(grid).to(device).eval()
    rgb = torch.randn(1, 616, 384, device=device)
    dep = torch.randn(1, 616, 384, device=device)
    xyz = torch.randn(1, 616, 48, device=device)
    val = torch.ones(1, 616, 1, device=device)
    dino = AutoModel.from_pretrained('/data/models/dinov3').to(device).eval()
    dfm = create_defm_model('defm_vit_s14', pretrained=True,
                            pretrained_path='/data/models/defm_vit_s14.pth').to(device).eval()
    image = torch.randn(1, 3, 352, 448, device=device)
    depth = torch.randn(1, 3, 308, 392, device=device)

    def measure(fn, warmup=10, runs=50):
        with torch.inference_mode():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(runs):
                fn()
            torch.cuda.synchronize()
        return (time.perf_counter() - start) / runs * 1000.0

    result = dict(
        dino_ms=measure(lambda: dino(pixel_values=image, output_hidden_states=True)),
        defm_ms=measure(lambda: dfm.get_intermediate_layers(
            depth, n=[7, 9, 11], reshape=True, return_class_token=False)),
        fusion_head_ms=measure(lambda: fusion(rgb, dep, xyz, val)),
    )
    return json.dumps(result)


@app.local_entrypoint()
def main(action: str = 'run', out: str = 'out/contact_rl/v3_01/probe2/probe_stereopatch_modal.json',
         epochs: int = 80, batch_size: int = 4, seed: int = 52001,
         width: int = 448, height: int = 352, rgb_only: bool = False) -> None:
    if action == 'bench':
        print(bench.remote())
        return
    if action == 'upload':
        root = Path.cwd()
        dino = next((Path.home()/'.cache/huggingface/hub').glob(
            'models--facebook--dinov3-vits16plus-pretrain-lvd1689m/snapshots/*'))
        defm = next((Path.home()/'.cache/huggingface/hub').glob(
            'models--leggedrobotics--defm/snapshots/*/defm_vit_s14.pth'))
        probe2 = root/'out/contact_rl/v3_01/probe2'
        with volume.batch_upload(force=True) as batch:
            for name in ('frames.npz', 'frames.json', 'las2_h_masked.npz'):
                batch.put_file(probe2/name, f'/probe2/{name}')
            for name in ('config.json', 'model.safetensors', 'preprocessor_config.json'):
                batch.put_file(dino/name, f'/models/dinov3/{name}')
            batch.put_file(defm, '/models/defm_vit_s14.pth')
        print('uploaded probe2 inputs and frozen weights')
        return
    raw = probe.remote('/data/probe2', 'las2_h_masked.npz', epochs, batch_size, seed,
                       width, height, rgb_only)
    report = json.loads(raw)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))
