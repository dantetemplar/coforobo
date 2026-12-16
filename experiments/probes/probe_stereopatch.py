"""Stage 1a visual probe with the chosen RGB-D stack on trajectory frames.

Frozen DINOv3 ViT-S+/16 (RGB) + DeFM ViT-S/14 (metric LAS2-H depth) fused by
the two-block StereoPatch asymmetric cross-attention, then the 64-latent
cross-attention resampler and a 3-D portafilter-position regression head.
Inputs are rectified left RGB crop (608x448) and LAS2-H masked disparity from
out/contact_rl/v3_01/probe2. Encoders stay frozen; only projections, fusion,
3-D position embedding and readout are trained. Labels are simulator truth,
used for supervised evaluation only.

    python experiments/probes/probe_stereopatch.py \
        out/contact_rl/v3_01/probe2 las2_h_masked.npz \
        out/contact_rl/v3_01/probe2/probe_stereopatch.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2] if len(SCRIPT.parents) > 2 else SCRIPT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from coforobo.perception.stereopatch import Grid, StereoPatch, sinusoid
except ModuleNotFoundError:  # Modal image keeps the two files side by side.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stereopatch import Grid, StereoPatch, sinusoid

DINO_ID = 'facebook/dinov3-vits16plus-pretrain-lvd1689m'
DEFM_NAME = 'defm_vit_s14'
DINO_LAYERS = (8, 10, 12)
DEFM_LAYERS = (7, 9, 11)
MARGIN = 128
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HOLDOUT = ('turn3', 'clear3')


def digest(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_inputs(folder: Path, depth_file: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    meta = json.loads((folder/'frames.json').read_text())
    with np.load(folder/'frames.npz') as data:
        left = np.ascontiguousarray(data['left'][:, :, MARGIN:, :])
        tool = data['tool'].astype(np.float32)
    with np.load(folder/depth_file) as data:
        disp = data['disparity'].astype(np.float32)
    focal = float(meta['geometry']['focal_px'])
    baseline = float(meta['geometry']['baseline_m'])
    valid = np.isfinite(disp) & (disp > 0)
    depth = np.zeros_like(disp, dtype=np.float32)
    depth[valid] = focal * baseline / disp[valid]
    mask = valid.astype(np.float32)
    return left, depth, tool, meta, mask


def patch_positions(depth: torch.Tensor, mask: torch.Tensor, grid: Grid,
                    geometry: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-averaged metric depth -> camera-frame 3-D positions -> 48-d sinusoid."""
    b, height, width = depth.shape
    num = F.interpolate((depth * mask)[:, None], size=(grid.height, grid.width), mode='area')[:, 0]
    den = F.interpolate(mask[:, None], size=(grid.height, grid.width), mode='area')[:, 0]
    dm = num / den.clamp_min(1e-6)
    valid = (den > 0.05).float()
    ys = (torch.arange(grid.height, dtype=torch.float32, device=depth.device) + 0.5) * height / grid.height
    xs = (torch.arange(grid.width, dtype=torch.float32, device=depth.device) + 0.5) * width / grid.width
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    focal = float(geometry['focal_px'])
    cx, cy = float(geometry['cx']), float(geometry['cy'])
    z = torch.where(valid > 0, dm, torch.zeros_like(dm))
    x = (xx[None] - cx) / focal * z
    y = (yy[None] - cy) / focal * z
    xyz = torch.stack([x / 2.0, y / 2.0, z / 2.0, z / 2.0], dim=-1).reshape(b, -1, 4)
    features = sinusoid(xyz) * valid.reshape(b, -1, 1)
    return features, valid.reshape(b, -1, 1)


def extract_features(folder: Path, depth_file: str, width: int, height: int, device: str,
                     dino_path: str | None, defm_path: str | None, batch_size: int,
                     depth_enabled: bool, progress: bool) -> dict[str, Any]:
    import defm
    from defm.model_factory import create_defm_model
    from transformers import AutoModel

    left, depth, tool, meta, mask = read_inputs(folder, depth_file)
    geometry = meta['geometry']
    grid = Grid(height // 16, width // 16)
    target_depth = (grid.height * 14, grid.width * 14)
    dino = AutoModel.from_pretrained(dino_path or DINO_ID).eval().to(device)
    dfm = create_defm_model(DEFM_NAME, pretrained=True, pretrained_path=defm_path).eval().to(device)
    for model in (dino, dfm):
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    rgb_rows: list[torch.Tensor] = []
    depth_rows: list[torch.Tensor] = []
    xyz_rows: list[torch.Tensor] = []
    valid_rows: list[torch.Tensor] = []
    total = len(left)
    start = time.time()
    with torch.inference_mode():
        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            rgb = torch.from_numpy(left[start_idx:end_idx]).permute(0, 3, 1, 2).float().to(device)
            rgb = F.interpolate(rgb / 255.0, size=(height, width), mode='bilinear', align_corners=False)
            rgb = (rgb - mean) / std
            hidden = dino(pixel_values=rgb, output_hidden_states=True).hidden_states
            rgb_tokens = torch.stack([hidden[i][:, 5:] for i in DINO_LAYERS], dim=0).mean(0)
            rgb_rows.append(rgb_tokens.cpu().half())
            if depth_enabled:
                dep_np = depth[start_idx:end_idx]
                mask_np = mask[start_idx:end_idx]
                dfm_in = defm.preprocess_depth_batch(
                    dep_np, target_size=target_depth, patch_size=14, device='cpu').float().to(device)
                valid_mask = F.interpolate(
                    torch.from_numpy(mask_np)[:, None], size=target_depth, mode='nearest')[:, 0]
                dfm_in = dfm_in * (valid_mask > 0.5).float()[:, None].to(device)
                layers = dfm.get_intermediate_layers(
                    dfm_in, n=list(DEFM_LAYERS), reshape=True, return_class_token=False)
                depth_tokens = torch.stack(list(layers), dim=0).mean(0)
                depth_tokens = depth_tokens.flatten(2).transpose(1, 2)
                depth_rows.append(depth_tokens.cpu().half())
                xyz, valid = patch_positions(
                    torch.from_numpy(dep_np), torch.from_numpy(mask_np), grid, geometry)
                xyz_rows.append(xyz)
                valid_rows.append(valid)
            if progress:
                print(f'features {end_idx}/{total} ({time.time()-start:.1f}s)', flush=True)
    result: dict[str, Any] = dict(
        rgb=torch.cat(rgb_rows), grid=[grid.height, grid.width], resolution=[width, height],
        frames=digest(folder/'frames.npz'), depth_file=digest(folder/depth_file),
        depth_file_name=depth_file, dino_layers=list(DINO_LAYERS), defm_layers=list(DEFM_LAYERS),
    )
    if depth_enabled:
        result.update(depth=torch.cat(depth_rows), xyz=torch.cat(xyz_rows),
                      xyz_valid=torch.cat(valid_rows))
    return result


def load_or_extract(folder: Path, depth_file: str, width: int, height: int, device: str,
                    dino_path: str | None, defm_path: str | None, batch_size: int,
                    depth_enabled: bool, cache_path: Path | None, refresh: bool,
                    progress: bool) -> dict[str, Any]:
    if cache_path is not None and cache_path.exists() and not refresh:
        cached = torch.load(cache_path, map_location='cpu', weights_only=False)
        expected = dict(grid=[height // 16, width // 16], resolution=[width, height],
                        depth_file_name=depth_file, frames=digest(folder/'frames.npz'),
                        depth_file=digest(folder/depth_file))
        if all(cached.get(k) == v for k, v in expected.items()) and (
                not depth_enabled or 'depth' in cached):
            if progress:
                print('using cached features', cache_path, flush=True)
            return cast(dict[str, Any], cached)
    features = extract_features(
        folder, depth_file, width, height, device, dino_path, defm_path, batch_size,
        depth_enabled, progress)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_path.with_suffix('.partial.pt')
        torch.save(features, partial)
        partial.replace(cache_path)
    return features


def train_and_evaluate(folder: Path, depth_file: str, out: Path, *, epochs: int = 80,
                       seed: int = 52001, width: int = 448, height: int = 352,
                       batch_size: int = 4, rgb_only: bool = False, device: str | None = None,
                       dino_path: str | None = None, defm_path: str | None = None,
                       cache_path: Path | None = None, refresh: bool = False,
                       progress: bool = True) -> dict[str, Any]:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    meta = json.loads((folder/'frames.json').read_text())
    episodes = np.array([row['episode'] for row in meta['frames']])
    val_mask = np.isin(episodes, HOLDOUT)
    train_idx, val_idx = np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
    features = load_or_extract(folder, depth_file, width, height, dev, dino_path, defm_path,
                               batch_size, not rgb_only, cache_path, refresh, progress)
    grid = Grid(*features['grid'])
    rgb = cast(torch.Tensor, features['rgb']).float()
    depth_tokens = cast(torch.Tensor, features.get('depth')) if not rgb_only else None
    depth_tokens = depth_tokens.float() if depth_tokens is not None else None
    xyz = cast(torch.Tensor, features.get('xyz')).float() if not rgb_only else None
    xyz_valid = cast(torch.Tensor, features.get('xyz_valid')).float() if not rgb_only else None
    _, _, tool, _, _ = read_inputs(folder, depth_file)
    targets = torch.from_numpy(tool)
    model = StereoPatch(grid, depth=not rgb_only).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    nparams = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    y_tr = targets[train_idx]
    y_va = targets[val_idx]
    baseline = (y_va - y_tr.mean(0)).norm(dim=1) * 1000.0
    y_mean = y_tr.mean(0, keepdim=True)

    def forward_index(index: np.ndarray | torch.Tensor, batch: int = 4) -> torch.Tensor:
        outputs = []
        index = np.asarray(index)
        with torch.inference_mode():
            for i in range(0, len(index), batch):
                idx = index[i:i+batch]
                rt = rgb[idx].to(dev)
                dt = depth_tokens[idx].to(dev) if depth_tokens is not None else None
                xt = xyz[idx].to(dev) if xyz is not None else None
                vt = xyz_valid[idx].to(dev) if xyz_valid is not None else None
                outputs.append(model(rt, dt, xt, vt).cpu())
        return torch.cat(outputs) + y_mean

    start = time.time()
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(train_idx))
        epoch_loss = 0.0
        for k in range(0, len(train_idx), batch_size):
            idx = train_idx[permutation[k:k+batch_size].numpy()]
            rt = rgb[idx].to(dev)
            dt = depth_tokens[idx].to(dev) if depth_tokens is not None else None
            xt = xyz[idx].to(dev) if xyz is not None else None
            vt = xyz_valid[idx].to(dev) if xyz_valid is not None else None
            pred = model(rt, dt, xt, vt)
            yb = targets[idx].to(dev) - y_mean.to(dev)
            loss = F.smooth_l1_loss(pred, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            epoch_loss += float(loss)
        scheduler.step()
        if progress and ((epoch + 1) % 20 == 0 or epoch == 0):
            model.eval()
            val_pred = forward_index(val_idx)
            err = (val_pred - y_va).norm(dim=1) * 1000.0
            print(epoch + 1, 'loss', round(epoch_loss / max(1, len(train_idx) // batch_size), 4),
                  'valid mm med/p90', round(float(err.median()), 3), round(float(err.quantile(.9)), 3),
                  flush=True)
    model.eval()
    val_pred = forward_index(val_idx)
    train_pred = forward_index(train_idx)
    err = (val_pred - y_va).norm(dim=1) * 1000.0
    etr = (train_pred - y_tr).norm(dim=1) * 1000.0
    report: dict[str, Any] = dict(
        encoder='stereopatch', rgb_encoder=DINO_ID, depth_encoder='leggedrobotics/' + DEFM_NAME,
        rgb_layers=list(DINO_LAYERS), depth_layers=list(DEFM_LAYERS), resolution=[width, height],
        grid=[grid.height, grid.width], tokens=grid.tokens, depth=not rgb_only,
        holdout=list(HOLDOUT), train_frames=len(train_idx), val_frames=len(val_idx),
        parameters_trainable=nparams, epochs=epochs, batch_size=batch_size, seed=seed,
        seconds=round(time.time() - start, 1), device=dev,
        val_mm=dict(median=float(err.median()), p90=float(err.quantile(.9)), max=float(err.max())),
        train_mm=dict(median=float(etr.median()), p90=float(etr.quantile(.9))),
        mean_baseline_mm=dict(median=float(baseline.median()), p90=float(baseline.quantile(.9)),
                              mean=float(baseline.mean())),
        criterion_mm=3.0, passes=bool(err.median() <= 3.0), torch=torch.__version__,
        frames=features['frames'], depth_file=features['depth_file'],
        depth_file_name=depth_file, cache=str(cache_path) if cache_path else None,
    )
    if dino_path:
        report['dino_path'] = dino_path
    if defm_path:
        report['defm_path'] = defm_path
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix('.partial.json')
    partial.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    partial.replace(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('depth_file', type=str)
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--seed', type=int, default=52001)
    parser.add_argument('--width', type=int, default=448)
    parser.add_argument('--height', type=int, default=352)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--rgb-only', action='store_true')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--dino-path', type=str, default=None)
    parser.add_argument('--defm-path', type=str, default=None)
    parser.add_argument('--cache', type=Path, default=None)
    parser.add_argument('--refresh-cache', action='store_true')
    args = parser.parse_args()
    report = train_and_evaluate(
        args.folder, args.depth_file, args.out, epochs=args.epochs, seed=args.seed,
        width=args.width, height=args.height, batch_size=args.batch_size,
        rgb_only=args.rgb_only, device=args.device, dino_path=args.dino_path,
        defm_path=args.defm_path, cache_path=args.cache, refresh=args.refresh_cache)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
