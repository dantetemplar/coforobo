"""Fine-tune a separate action head on paired clean and photometric DINO crops."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.cache_sensor import CACHE, DEV, RECIPES, cached_file
from coforobo.perception.dino_chunks import Vision, CHECKPOINT, expand
from coforobo.perception.dino_encoder import OUT, SHA256, digest
from coforobo.perception.dino_features import TRAIN
from coforobo.policies.train_dino import demonstrations

NIGHT = OUT / 'night'


def training_data(base):
    with np.load(OUT / 'dino/dino_features.npz') as data:
        features = torch.from_numpy(data['features'][:TRAIN].copy())
        projection = torch.from_numpy(data['proj'])
    # The clean feature cache precedes weak-patch downweighting. Use the same
    # scaling as the deployed baseline, without refitting PCA on test images.
    scale = base['proj'][:, :, 0].norm(dim=1) / projection[:, :, 0].norm(dim=1)
    features *= scale.view(1, 3, 2, 10, 12, 1)
    check = digest(CHECKPOINT)
    variants = []
    for recipe in RECIPES:
        with np.load(cached_file(recipe), allow_pickle=False) as data:
            if (data['encoder_hash'].item() != SHA256 or data['weights_hash'].item() != check
                    or data['recipe'].item() != recipe or int(data['split']) != TRAIN):
                raise ValueError(f'Feature source mismatch: {recipe}')
            variants.append(torch.from_numpy(data['features'][:TRAIN].copy()))
    return features, torch.stack(variants, dim=1)


@torch.no_grad()
def metrics(model, probes, target, values):
    model.eval()
    result = {}
    for key, x in probes.items():
        predicted = model(x)
        codes = predicted.numpy().clip(-3, 3)
        diff = expand(codes) - expand(target.numpy())
        # Compare actual joint-space readouts against a common BC reference;
        # a constant predictor cannot score well just by ignoring the camera.
        grip = np.abs(diff @ values[4, :, 20, 17:24]) * 1000
        press = np.abs(diff @ values[12, :, 104, 31:38]) * 1000
        result[key] = dict(grip_mae_mrad=float(grip.mean()), press_mae_mrad=float(press.mean()),
                           code_mae=float((predicted-target).abs().mean()))
    return result


def train(name, epochs, batch):
    if not name.startswith('stream_') or Path(name).name != name:
        raise ValueError('Expected simple stream_* name')
    destination = NIGHT / f'{name}.pt'
    if destination.exists():
        raise FileExistsError('Refuse to replace an existing actor')
    torch.manual_seed(7251)
    base = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    clean, augmented = training_data(base)
    with np.load(CACHE / 'probe.npz') as archive:
        probes = {key: torch.from_numpy(archive[key]) for key in archive.files}
    target = torch.tensor(demonstrations()[0], dtype=torch.float32)
    dev = target[TRAIN:TRAIN+DEV]
    model = Vision()
    model.load_state_dict(base['vision'])
    values = base['values'].numpy()
    before = metrics(model, probes, dev, values)
    with torch.no_grad():
        anchor = torch.cat([model(x) for x in clean.split(batch)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00001)
    history = []
    start = time.monotonic()
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(TRAIN).split(batch):
            # Balanced: a clean and an augmented reading from the same scene.
            aug = augmented[idx, torch.randint(len(RECIPES), size=(len(idx),))]
            x = torch.cat([clean[idx], aug])
            a, b = model(x + .005*torch.randn_like(x)).chunk(2)
            target_actions = target[idx]
            loss = (F.mse_loss(a, target_actions) + F.mse_loss(b, target_actions)
                    + .25*F.mse_loss(a, anchor[idx]) + .25*F.mse_loss(b, a.detach()))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        scheduler.step()
        if epoch == 0 or (epoch+1) % 10 == 0 or epoch+1 == epochs:
            score = metrics(model, probes, dev, values)
            history.append(dict(epoch=epoch+1, errors=score))
            print('epoch', epoch+1, 'elapsed', round(time.monotonic()-start, 1), 'grip mrad',
                  {key: round(v['grip_mae_mrad'], 3) for key, v in score.items()}, flush=True)
    # Copy the trained recurrent head unchanged. Only the image-to-joint head
    # is different. No fine-tuning on the 32 development crops.
    parent = NIGHT / 'stream_v1.pt'
    params = torch.load(parent, map_location='cpu', weights_only=True)
    params.update(vision=model.state_dict(), base_digest=digest(CHECKPOINT),
                  parent_digest=digest(parent), vision_epochs=epochs)
    tmp = destination.with_suffix('.partial.pt')
    torch.save(params, tmp)
    tmp.replace(destination)
    report = dict(train=TRAIN, development=DEV, recipes=RECIPES, epochs=epochs, batch=batch,
                  before=before, history=history, after=history[-1]['errors'])
    destination.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(destination, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='stream_aug1')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error('Expected positive training parameters')
    torch.set_num_threads(args.threads)
    train(args.name, args.epochs, args.batch)
