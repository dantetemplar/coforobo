"""Build an additional DINO key dictionary under sensor shift, from training scenes only.

Each bank uses the same four teacher trajectories as dino_history.py. A bank
is a complete visual regime, not an independently chosen exemplar per joint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_chunks import CHUNK, CHECKPOINT
from coforobo.perception.dino_encoder import Dino, OUT, crop, digest
from coforobo.perception.sensor_stress import corrupt

NIGHT = OUT / 'night'
DIRECTORY = NIGHT / 'keybank'
PROFILES = ('clean', 'combined', 'noise', 'jpeg')


def training_views():
    import mujoco as mj
    from coforobo.perception.dino_history import demo
    from coforobo.perception.head_camera import ROWS, COLS, capture
    from coforobo.world.pickup_bc import worker_model

    with np.load(OUT / 'policy/policy_actions.npz') as data:
        scenes = data['x'][data['verified'][:4]]
    model = worker_model()
    grinder = model.body('grinder').pos[:2].copy()
    data = mj.MjData(model)
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for i, scene in enumerate(scenes):
            cached = DIRECTORY / f'views_{i}.npz'
            if cached.exists():
                with np.load(cached) as archive:
                    np.testing.assert_array_equal(archive['scene'], scene)
                    views = archive['views']
            else:
                model.body('grinder').pos[:2] = grinder
                states = demo((i, scene))
                model.body('grinder').pos[:2] = grinder + scene[3:]
                views = []
                for q in states[:26666:CHUNK]:
                    data.qpos[:] = q
                    mj.mj_forward(model, data)
                    views.append(capture(renderer, data).rgb)
                views = np.stack(views)
                tmp = cached.with_suffix('.partial.npz')
                np.savez_compressed(tmp, views=views, scene=scene)
                tmp.replace(cached)
                del states
            print('Training scene', i, 'views', len(views), flush=True)
            yield views


def encode(encoder, views, profile, seed):
    rng = np.random.default_rng(seed)
    images = np.stack([crop(corrupt(v, profile, rng)) for v in views])
    keys = [encoder(images[i:i+4])[:, -1].numpy() for i in range(0, len(images), 4)]
    return np.concatenate(keys).reshape(len(images), -1)


def fit():
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    destination = DIRECTORY / 'regimes.npz'
    if destination.exists():
        raise FileExistsError('Refuse to replace a published visual dictionary')
    encoder = Dino()
    original = np.load(OUT / 'dino_history.npy').astype(np.float32)
    banks = {key: np.zeros_like(original[0].reshape(len(original[0]), -1)) for key in PROFILES}
    for i, views in enumerate(training_views()):
        for j, profile in enumerate(PROFILES):
            keys = encode(encoder, views, profile, 8442+100*i+j)
            if profile == 'clean':
                # Alignment guard: the newly rendered trajectory must agree
                # with the original training keys, not just match the count.
                drift = np.mean((keys-original[i].reshape(keys.shape))**2, axis=1)
                print('Clean key drift', i, 'max', float(drift.max()), flush=True)
                if not np.isfinite(drift).all() or drift.max() > .2:
                    raise RuntimeError('Replayed teacher differs from the original visual memory')
            banks[profile] += keys / len(original)
        print('Augmented scene', i, flush=True)
    # Keep the original clean bank bit-for-bit unchanged at deployment.
    del banks['clean']
    tmp = destination.with_suffix('.partial.npz')
    np.savez(tmp, profiles=list(banks), extra_keys=np.stack(list(banks.values())).astype(np.float16),
             history_hash=digest(OUT / 'dino_history.npy'), base_hash=digest(CHECKPOINT))
    tmp.replace(destination)
    return destination


def diagnose(path):
    from coforobo.perception.dino_chunks import visual_cost
    # Development-only replay. These observations are not used to fit banks.
    with np.load(OUT / 'dino_run.npz') as run:
        images = run['rgb']
        choices = run['attention'].argmax(1)
    original = np.load(OUT / 'dino_history.npy').astype(np.float32).mean(0)
    original = original.reshape(len(original), -1)
    with np.load(path) as data:
        extra = data['extra_keys'].astype(np.float32)
    encoder = Dino()
    report = {}
    for profile in PROFILES:
        tokens = encode(encoder, images, profile, 32201)
        old, revised, wrong = [], [], []
        for i, (features, key) in enumerate(zip(tokens, choices, strict=True)):
            old.append(float(visual_cost(original, features)[key]))
            cost = visual_cost(original, features, extra)
            revised.append(float(cost[key]))
            # Negative control: feed the forward-looking image during each
            # later maneuver, without changing its expected robot posture.
            if i:
                wrong.append(float(visual_cost(original, tokens[0], extra)[key]))
        row = dict(samples=len(tokens), refused_clean_bank=sum(c > 1.8 for c in old),
                   refused_multibank=sum(c > 1.8 for c in revised), max_cost=max(revised),
                   stale_rejected=sum(c > 1.8 for c in wrong), stale_total=len(wrong))
        report[profile] = row
        print(profile, row, flush=True)
    (DIRECTORY / 'diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False))


def publish(parent, name):
    for stem in (parent, name):
        if Path(stem).name != stem or not stem.startswith('stream_'):
            raise ValueError('Expected simple stream_* name')
    output = NIGHT / f'{name}.pt'
    if output.exists():
        raise FileExistsError(output)
    params = torch.load(NIGHT / f'{parent}.pt', map_location='cpu', weights_only=True)
    with np.load(DIRECTORY / 'regimes.npz', allow_pickle=False) as data:
        if digest(CHECKPOINT) != data['base_hash'].item() or digest(OUT/'dino_history.npy') != data['history_hash'].item():
            raise ValueError('Parent model or original visual keys changed')
        params.update(extra_visual_keys=torch.from_numpy(data['extra_keys']),
                      clean_history_hash=data['history_hash'].item(), profiles=data['profiles'].tolist())
    tmp = output.with_suffix('.partial.pt')
    torch.save(params, tmp)
    tmp.replace(output)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--publish', metavar='NAME')
    parser.add_argument('--parent', default='stream_aug1')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.fit:
        fit()
    if args.diagnose:
        diagnose(DIRECTORY / 'regimes.npz')
    if args.publish:
        publish(args.parent, args.publish)
    if not (args.fit or args.diagnose or args.publish):
        parser.error('Select --fit, --diagnose and/or --publish')
