"""Train and evaluate the stage 1 RGB-D probe on synthetic frames.

The probe predicts the portafilter position (camera frame, metres) from the
64 learned latents. Scenes 0..18 train, scenes 19..23 validate. Reports
median/90th percentile 3D error in mm; ablation: RGB-only vs RGB+D.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.perception.rgbd_encoder import Encoder, load_batch


def run(folder, depth_file, out, depth=True, epochs=140, seed=52001, dense=False, full=False):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    meta = json.loads((folder/'frames.json').read_text())
    if 'episode' in meta['frames'][0]:
        hold = {'turn3', 'clear3'}
        val_mask = np.array([r['episode'] in hold for r in meta['frames']])
    else:
        scenes = np.array([r['scene'] for r in meta['frames']])
        split = int(scenes.max())+1-8
        val_mask = scenes >= split
    tr, va = np.flatnonzero(~val_mask), np.flatnonzero(val_mask)
    rgb_tr, d_tr, m_tr, y_tr = load_batch(folder, depth_file, tr)
    rgb_va, d_va, m_va, y_va = load_batch(folder, depth_file, va)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Encoder(depth=depth, dense=dense, full=full).to(dev)
    # trainable parameters only (DINO frozen)
    params = [p for p in model.parameters() if p.requires_grad]
    nparams = sum(p.numel() for p in params)
    with torch.no_grad():
        cache = folder/('dino_tokens_full.pt' if full else 'dino_tokens.pt')
        if cache.exists():
            both = torch.load(cache, map_location='cpu', weights_only=True)
            tok_tr, tok_va = both['train'].float().to(dev), both['val'].float().to(dev)
        else:
            model.dino.eval()
            tok_all = torch.cat([model.tokens(rgb_tr[i:i+4].to(dev)).cpu() for i in range(0, len(tr), 4)])
            tok_va0 = torch.cat([model.tokens(rgb_va[i:i+4].to(dev)).cpu() for i in range(0, len(va), 4)])
            tok_tr, tok_va = tok_all.to(dev), tok_va0.to(dev)
            torch.save(dict(train=tok_all.half(), val=tok_va0.half()), cache)
    opt = torch.optim.AdamW(params, lr=1e-3 if dense else 2e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    baseline = (y_va-y_tr.mean(0)).norm(dim=1)*1000
    y_mean = torch.zeros(1, 3) if dense else y_tr.mean(0, keepdim=True)

    def predict(rgb, d, m, tok):
        outs = []
        with torch.no_grad():
            for i in range(0, len(rgb), 4):
                outs.append(model(rgb[i:i+4].to(dev), d[i:i+4].to(dev), m[i:i+4].to(dev),
                                  tokens=tok[i:i+4]).cpu())
        return torch.cat(outs)+y_mean.cpu()
    if dense:
        gu = torch.arange(154, device=dev).float()+.5
        gv = torch.arange(112, device=dev).float()+.5
        vv, uu = torch.meshgrid(gv, gu, indexing='ij')
        ug, vg = uu.reshape(1, -1), vv.reshape(1, -1)
    start = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr))
        for k in range(0, len(tr), 4 if dense else 8):
            idx = perm[k:k+(4 if dense else 8)]
            yb = y_tr[idx].to(dev)
            pred = model(rgb_tr[idx].to(dev), d_tr[idx].to(dev), m_tr[idx].to(dev), tokens=tok_tr[idx])
            loss = nn.functional.smooth_l1_loss(pred, yb-y_mean.to(dev))
            if dense:
                u = (380.54876757037914*yb[:, 0]/yb[:, 2]+387.3888473175917)*154/608
                v = (380.54876757037914*yb[:, 1]/yb[:, 2]+223.5)*112/448
                tgt = torch.exp(-((ug-u[:, None])**2+(vg-v[:, None])**2)/(2*6.**2))
                tgt = tgt/tgt.sum(1, keepdim=True)
                ce = -(tgt*(torch.log_softmax(model.last_logits.flatten(1), 1).clamp_min(-20.))).sum(1).mean()
                loss = loss+0.1*ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if (ep+1) % 20 == 0 or ep == 0:
            model.eval()
            pv = predict(rgb_va, d_va, m_va, tok_va)
            err = (pv-y_va).norm(dim=1)*1000
            print(ep+1, 'loss', round(float(loss), 4), 'valid mm med/p90', err.median().item(),
                  err.quantile(.9).item(), flush=True)
    model.eval()
    pv = predict(rgb_va, d_va, m_va, tok_va)
    pt = predict(rgb_tr, d_tr, m_tr, tok_tr)
    err = (pv-y_va).norm(dim=1)*1000
    etr = (pt-y_tr).norm(dim=1)*1000
    report = dict(depth=depth, train_scenes=19, val_scenes=5, train_frames=len(tr), val_frames=len(va),
                  parameters_trainable=nparams, epochs=epochs, seconds=round(time.time()-start, 1),
                  val_mm=dict(median=float(err.median()), p90=float(err.quantile(.9)), max=float(err.max())),
                  train_mm=dict(median=float(etr.median()), p90=float(etr.quantile(.9))),
                  mean_baseline_mm=dict(median=float(baseline.median()), p90=float(baseline.quantile(.9)), mean=float(baseline.mean())),
                  criterion_mm=3., passes=bool(err.median() <= 3.),
                  device=dev, frames=digest(folder/'frames.npz'), depth_file=digest(folder/depth_file),
                  torch=torch.__version__)
    save(out, report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('depth_file', type=str)
    p.add_argument('out', type=Path)
    p.add_argument('--epochs', type=int, default=140)
    p.add_argument('--rgb-only', action='store_true')
    p.add_argument('--dense', action='store_true')
    p.add_argument('--full-res', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    r = run(a.folder, a.depth_file, a.out, depth=not a.rgb_only, epochs=a.epochs, dense=a.dense, full=a.full_res)
    print(json.dumps(r, indent=2))
