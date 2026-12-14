"""Cache frozen DINO tokens for repeatable sensor augmentation experiments.

Every source image keeps its original split. Only development images 1568:1600
are used for preliminary diagnostics, never the independent physical rollouts.
"""
import argparse
import hashlib
import time

import cv2
import numpy as np
import torch

from coforobo.perception.dino_chunks import CHECKPOINT
from coforobo.perception.dino_encoder import Dino, OUT, SHA256, digest
from coforobo.perception.dino_features import TRAIN
from coforobo.perception.sensor_stress import corrupt

CACHE = OUT / 'night/photometric'
DEV = 32
RECIPES = ('grain', 'codec', 'mixed')


def compress_patch(patch, quality):
    # The original crop begins at (164, 200); preserve alignment of the
    # 16-pixel JPEG MCU grid in both 544-wide images. Border content remains
    # approximate because the offline dataset only stores the centre crop.
    a = np.pad(patch, ((0, 0), (8, 8), (4, 12), (0, 0)), mode='edge')
    bgr = np.hstack(a)[..., ::-1]
    ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return np.stack(np.split(image, 2, axis=1))[:, 8:-8, 4:-12]


def augment(pair, recipe, rng):
    if recipe not in RECIPES:
        raise ValueError('Invalid augmentation')
    gain = rng.uniform(.84, 1.16)
    x = pair.astype(np.float32) * gain
    if recipe != 'codec':
        x += rng.uniform(.25, 3.) * rng.standard_normal(x.shape, dtype=np.float32)
    x = np.rint(x).clip(0, 255).astype(np.uint8)
    if recipe != 'grain':
        x = compress_patch(x, int(rng.integers(89, 99)))
    return x


def features(dino, mean, proj, images):
    with torch.inference_mode():
        raw = dino(images).half().float().reshape(len(images), 720, 384)
        z = raw - mean
        novelty = z.square().mean((1, 2))
        x = torch.matmul(z.unsqueeze(-2), proj).reshape(len(images), 3, 2, 10, 12, 8)
    return x.numpy(), novelty.numpy()


def cached_file(recipe):
    return CACHE / f'{recipe}.npz'


def cache(recipes, batch_size):
    CACHE.mkdir(exist_ok=True, parents=True)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    mean, proj = checkpoint['mean'], checkpoint['proj']
    del checkpoint
    encoder = Dino()
    with np.load(OUT / 'policy/policy_images.npz') as data:
        images = data['patches'][:TRAIN+DEV]
    source_hash = hashlib.sha256(images).hexdigest()
    for recipe in recipes:
        path = cached_file(recipe)
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                if (existing['images_hash'].item() != source_hash or existing['weights_hash'].item() != digest(CHECKPOINT)
                        or existing['encoder_hash'].item() != SHA256 or existing['recipe'].item() != recipe):
                    raise RuntimeError(f'Incompatible cache {path}')
            print('Reusing', path, flush=True)
            continue
        start = time.monotonic()
        rng = np.random.default_rng(4110 + RECIPES.index(recipe))
        x = np.empty((len(images), 3, 2, 10, 12, 8), dtype=np.float32)
        scores = np.empty(len(images), dtype=np.float32)
        for i in range(0, len(images), batch_size):
            section = slice(i, i+batch_size)
            batch = np.stack([augment(pair, recipe, rng) for pair in images[section]])
            x[section], scores[section] = features(encoder, mean, proj, batch)
            if i % 128 == 0:
                print(recipe, i, '/', len(images), 'elapsed', round(time.monotonic()-start, 1), flush=True)
        temp = path.with_suffix('.partial.npz')
        np.savez(temp, features=x, novelty=scores, recipe=recipe, encoder_hash=SHA256,
                 weights_hash=digest(CHECKPOINT), images_hash=source_hash, split=TRAIN)
        temp.replace(path)
        print('Saved', path, 'novelty quantiles', np.quantile(scores, [.1, .5, .9, .99]), flush=True)
    # A separate, reproducible fixed corruption on the 32 development images.
    stress = CACHE / 'probe.npz'
    if not stress.exists():
        profiles = {}
        for recipe in ('clean', 'dim', 'bright', 'noise', 'jpeg', 'combined'):
            pairs = corrupt(images[TRAIN:], recipe, np.random.default_rng(4332))
            profiles[recipe] = np.concatenate([features(encoder, mean, proj, pairs[i:i+batch_size])[0]
                                               for i in range(0, len(pairs), batch_size)])
        temp = stress.with_suffix('.partial.npz')
        np.savez(temp, **profiles)
        temp.replace(stress)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipes', choices=RECIPES, nargs='+', default=RECIPES)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if min(args.batch, args.threads) < 1:
        parser.error('Expected positive batch and thread counts')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    cache(args.recipes, args.batch)
