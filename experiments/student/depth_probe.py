"""Paired training-only depth ablation. No simulator depth enters a live controller."""
from __future__ import annotations

import io
import json
from pathlib import Path

import modal
import numpy as np

from experiments.student.profile_cloud import profile_image

app = modal.App('coforobo-depth-probe')
ROOT = Path('out/contact_rl/v3_01/probe2')


def paired_depths(folder):
    def millimeters(z):
        out = np.zeros_like(z, dtype=np.uint16)
        valid = np.isfinite(z) & (z > 0)
        out[valid] = np.clip(np.rint(z[valid]*1000), 1, 65535).astype(np.uint16)
        return out

    meta = json.loads((folder/'frames.json').read_text())
    g = meta['geometry']
    with np.load(folder/'frames.npz') as data:
        truth = millimeters(data['z'])
    with np.load(folder/'las2_h_masked.npz') as data:
        disp = data['disparity']
    if truth.shape != disp.shape or len(truth) != len(meta['frames']):
        raise ValueError('Mismatched paired frames')
    z = np.zeros_like(disp)
    np.divide(g['focal_px']*g['baseline_m'], disp, where=np.isfinite(disp) & (disp > 0), out=z)
    return meta, millimeters(z), truth


def compare(reference, candidate):
    """Cosine alone can be misleading for features common to all images."""
    import torch
    from torch.nn import functional as F

    a, b = reference.float(), candidate.float()
    mu = a.mean(0, keepdim=True)
    score = F.cosine_similarity(a, b, dim=-1)
    return dict(cosine=score.mean().item(), p10=torch.quantile(score.flatten(), .1).item(),
                centered_cosine=F.cosine_similarity(a-mu, b-mu, dim=-1).mean().item(),
                relative_rms=((a-b).square().mean()/a.square().mean()).sqrt().item())


@app.function(image=profile_image(), gpu='L4', cpu=2, memory=8192, timeout=300, retries=0)
def probe(blob: bytes, geometry: dict, checkpoint: bytes):
    import torch

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from coforobo.policy.dense_student import load_dense
    from experiments.student.vision import encode

    torch.set_num_threads(1)
    policy = load_dense(io.BytesIO(checkpoint))
    with np.load(io.BytesIO(blob)) as archive:
        las, truth, other = archive['las'], archive['truth'], archive['other']

    @torch.inference_mode()
    def tokens(depth):
        blocks = []
        for start in range(0, len(depth), 16):
            x = depth[start:start+16]
            # Both backbones are independent. Identical constant RGB is discarded.
            blocks.append(encode(np.zeros((*x.shape, 3), np.uint8), x, geometry, dense=True))
        full = torch.cat(blocks).cuda()
        return dict(defm=full[:, :, 384:768], projected=policy.image_tokens(full)[:, 192:])

    ref = tokens(las)
    report = dict(frames=len(truth), las_valid=float((las>0).mean()), truth_valid=float((truth>0).mean()))
    import time

    import cv2

    from experiments.student.synthetic_depth import visible_batch
    cv2.setNumThreads(1)

    def variants():
        yield 'clean', truth
        yield 'truth_las_mask', np.where(las>0, truth, 0)
        yield 'wrong_episode', None
        corner = truth.copy()
        corner[:, 0, 0] = 0  # isolate the effect of min-max normalization
        yield 'corner', corner
        del corner
        visible_batch(truth[:16], geometry)
        for radius in (0, 1, 2, 3):
            start = time.perf_counter()
            depth = np.concatenate([visible_batch(truth[i:i+16], geometry, radius)
                                    for i in range(0, len(truth), 16)])
            report[f'geo{radius}_ms'] = 1000*(time.perf_counter()-start)/len(truth)
            yield f'geo{radius}', depth
            if radius == 1:
                # Expand only holes in the left view, not all depth gradients.
                for r in (1, 2):
                    kernel = np.ones((2*r+1, 2*r+1), np.uint8)
                    yield f'geo1_expand{r}', np.stack([np.where(cv2.erode(x, kernel)>0, x, 0) for x in depth])

    for key, depth in variants():
        trial = tokens(depth) if depth is not None else {k: v[other] for k, v in ref.items()}
        report[key] = {k: compare(ref[k], trial[k]) for k in ref}
        if depth is not None:
            report[key]['valid'] = float((depth>0).mean())
            report[key]['mask_iou'] = float(((depth==0) & (las==0)).sum()/((depth==0) | (las==0)).sum())
        print(key, report[key]['defm']['cosine'], flush=True)
    return report


@app.local_entrypoint()
def main(output: str = 'out/student03/depth_probe.json'):
    meta, las, truth = paired_depths(ROOT)
    episodes = np.array([x['episode'] for x in meta['frames']])
    other = np.roll(np.arange(len(las)), len(las)//2)
    if np.any(episodes[other] == episodes):
        raise ValueError('Invalid negative control')
    buf = io.BytesIO()
    np.savez_compressed(buf, las=las, truth=truth, other=other)
    report = probe.remote(buf.getvalue(), meta['geometry'], Path('out/student08/bc.pt').read_bytes())
    report['episodes'] = sorted(set(episodes.tolist()))
    Path(output).parent.mkdir(exist_ok=True, parents=True)
    Path(output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
