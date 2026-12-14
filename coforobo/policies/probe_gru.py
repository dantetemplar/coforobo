"""Isolate the 10 Hz recurrent correction head on archived grayscale slide tracks.

Offline diagnostic, not policy rollout: the teacher's initial command code is
perturbed to reproduce typical upstream uncertainty. No physical success claim.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from coforobo.perception.dino_encoder import OUT
from coforobo.policies.stream_net import StreamNet, preprocess

NIGHT = OUT / 'night'
PROFILES = ('clean', 'dim', 'bright', 'noise', 'jpeg', 'combined')


def jpeg_gray(pair, quality):
    # The GRU window starts at (238,248) in each eye. Preserve its offset
    # within JPEG's 8x8 luminance grid. Chroma is unavailable in this archive.
    two = np.pad(pair, ((0, 0), (0, 0), (6, 2)), mode='edge')
    ok, buf = cv2.imencode('.jpg', np.hstack(two), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return np.stack(np.split(decoded, 2, axis=1))[:, :, 6:-2]


def transform(track, gain, sigma, quality, rng):
    # Approximate independent RGB noise after arithmetic grayscale averaging.
    pixels = track.astype(np.float32)*gain
    if sigma:
        pixels += rng.standard_normal(track.shape, dtype=np.float32)*(sigma/np.sqrt(3.))
    raw = np.rint(pixels).clip(0, 255).astype(np.uint8)
    if quality:
        raw = np.stack([jpeg_gray(pair, quality) for pair in raw])
    return raw


def perturb(track, profile, rng):
    if profile not in PROFILES:
        raise ValueError(profile)
    gain = {'dim': .88, 'bright': 1.12, 'combined': .9}.get(profile, 1.)
    sigma = 2 if profile in ('noise', 'combined') else 0
    quality = 95 if profile in ('jpeg', 'combined') else None
    return transform(track, gain, sigma, quality, rng)


def gate_events(confidence, locked):
    # Mirror the actor's two consecutive positive observations and one-way
    # encoder latch. Stack the two booleans instead of peeking ahead.
    active = confidence > .8
    votes = torch.zeros_like(active)
    votes[:, 1:] = active[:, 1:] & active[:, :-1]
    return votes & ~locked.cummax(dim=1).values


@torch.no_grad()
def probe(model, path, seed=7674):
    with np.load(path) as a:
        frames = a['frames']
        q = torch.tensor(a['encoders'], dtype=torch.float32)
        codes = torch.tensor(a['codes'], dtype=torch.float32)
        moved = torch.tensor(a['moved'], dtype=torch.bool)
    normalized = (q-model.mean)/model.scale
    locked = (normalized[:, :, 20] > 1.5) | (normalized[:, :, 25].abs() > 6)
    positives = moved[:, -1]
    first_move = moved.int().argmax(1)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(codes[:, 0].shape, generator=generator)
    results = {}
    for profile in PROFILES:
        rng = np.random.default_rng(seed)
        x = []
        for group in np.array_split(frames, 8):
            images = np.stack([perturb(sequence, profile, rng) for sequence in group])
            x.append(preprocess(torch.from_numpy(images)))
        images = torch.cat(x)
        results[profile] = {}
        for jitter in (0., .055, .15):
            initial = codes[:, 0] + jitter*noise
            corrections, logits = [], []
            for i in range(0, len(images), 16):
                batch = slice(i, i+16)
                pred, score, _ = model(images[batch], q[batch], initial[batch])
                corrections.append(pred)
                logits.append(score)
            pred = torch.cat(corrections)
            votes = gate_events(torch.cat(logits).sigmoid(), locked)
            got = votes.any(1)
            first = votes.int().argmax(1)
            premature = got & positives & (first < first_move)
            detected = got & positives & ~premature
            delay = 100*(first-first_move)[detected].numpy()
            # Unconditional prediction error on the last unlocked input of
            # every moving track; no dropping missed or late detections.
            k = (~locked.cummax(1).values).sum(1)-1
            idx = torch.arange(len(k))[positives]
            error = (pred[idx, k[idx]] - codes[idx, k[idx]]).abs()
            results[profile][str(jitter)] = dict(
                moving=int(positives.sum()), stationary=int((~positives).sum()),
                detected=int(detected.sum()), early=int(premature.sum()),
                missed=int((~got & positives).sum()), false_alarm=int((got & ~positives).sum()),
                action_mae=float(error.mean()), median_delay_ms=float(np.median(delay)) if len(delay) else None)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', default='stream_v1')
    p.add_argument('--shard', type=int, default=3310)
    args = p.parse_args()
    if not args.method.startswith('stream_') or Path(args.method).name != args.method:
        p.error('Choose an existing streaming actor')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    params = torch.load(NIGHT / f'{args.method}.pt', map_location='cpu', weights_only=True)
    if args.shard in params['seeds']:
        p.error('Use a held-out track shard')
    network = StreamNet().eval()
    network.load_state_dict(params['net'])
    report = probe(network, NIGHT / f'tracks_{args.shard}.npz')
    for name, stats in report.items():
        print(name, stats['0.055'])
    (NIGHT / f'gru_{args.method}_{args.shard}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
