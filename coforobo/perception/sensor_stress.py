"""Probe DINO sensitivity before physical trials. No target coordinates or pose losses.

The first 32 validation images are development probes, never independent test
results. Report angular changes relative to the policy's own clean prediction.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from coforobo.perception.dino_chunks import DinoChunks, expand
from coforobo.perception.dino_encoder import OUT
from coforobo.perception.dino_features import TRAIN

PROFILES = ('clean', 'dim', 'bright', 'noise', 'jpeg', 'combined')


def corrupt(image, profile, rng):
    if profile == 'clean':
        return image
    if profile not in PROFILES:
        raise ValueError(f'Unknown sensor profile {profile}')
    gain = {'dim': .88, 'bright': 1.12, 'combined': .9}.get(profile, 1.)
    x = image.astype(np.float32)*gain
    if profile in ('noise', 'combined'):
        x += 2*rng.standard_normal(x.shape, dtype=np.float32)
    rgb = np.rint(x).clip(0, 255).astype(np.uint8)
    if profile in ('jpeg', 'combined'):
        # JPEG uses the entire side-by-side stereo message. The patch-based
        # offline approximation has different block boundaries than a full frame.
        def codec(pair):
            bgr = np.hstack(pair)[..., ::-1]
            ok, payload = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError('JPEG encoding failed')
            decoded = cv2.imdecode(payload, cv2.IMREAD_COLOR)
            return np.stack(np.split(decoded[..., ::-1], 2, axis=1))
        rgb = codec(rgb) if rgb.ndim == 4 else np.stack([codec(pair) for pair in rgb])
    return rgb


@torch.no_grad()
def scan(actor, pairs):
    """Use exactly the deployed encoder normalization and joint readout."""
    codes, novelty = [], []
    for batch in np.array_split(pairs, (len(pairs)+3)//4):
        tokens = actor.encoder(batch).half().float().reshape(len(batch), -1, 384)
        z = tokens - actor.mean
        novelty.extend(z.square().mean((1, 2)).tolist())
        features = torch.matmul(z.unsqueeze(-2), actor.proj).reshape(len(batch), 3, 2, 10, 12, 8)
        codes.extend(actor.vision(features).numpy())
    # Evaluate changes to the grasp and press arm targets at 5.00/15.44 s
    # of the offline dictionary, not labels given to the deployed actor.
    readout = expand(np.array(codes).clip(-3, 3))
    grip = readout @ actor.values[4, :, 20, 17:24]
    press = readout @ actor.values[12, :, 104, 31:38]
    return np.array(novelty), grip, press


def probe(method, start=TRAIN, count=32):
    from coforobo.policies.run_stream import create_actor
    actor = DinoChunks() if method == 'dino' else create_actor(method)
    with np.load(OUT / 'policy/policy_images.npz') as data:
        pairs = data['patches'][start:start+count]
    if len(pairs) != count or count < 1:
        raise ValueError('Incomplete probe set')
    result = {}
    for mode in PROFILES:
        changed = corrupt(pairs, mode, np.random.default_rng(4332))
        novelty, grip, press = scan(actor, changed)
        if mode == 'clean':
            base_grip, base_press = grip, press
        profile = dict(median_novelty=float(np.median(novelty)),
                       eligible_for_gru=int((novelty < 1.5).sum()),
                       grip_delta_mrad=float(1000*np.abs(grip-base_grip).mean()),
                       press_delta_mrad=float(1000*np.abs(press-base_press).mean()))
        result[mode] = profile
        print(mode, profile, flush=True)
    return dict(method=method, start=start, count=count, profiles=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', default='dino')
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--start', type=int, default=TRAIN)
    parser.add_argument('--output', type=Path, default=OUT / 'night/sensor_dev.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = probe(args.method, args.start, args.count)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
