"""Probe rejection of stale vs current stereo on an offline physical trajectory.

This evaluates fixed visual guards, not success at grasping. Motion is kept
identical so stale observations can be compared on exactly the same joints.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_chunks import CHUNK, HISTORY, DinoChunks, visual_cost
from coforobo.perception.dino_encoder import OUT, crop
from coforobo.perception.sensor_stress import corrupt

NIGHT = OUT / 'night'


def choices(keys, joints, times, visual, tokens, extra):
    if len(tokens) != len(times):
        raise ValueError('Missing observation')
    results = []
    for t, token in zip(times, tokens, strict=True):
        # t indexes past data for offline alignment only, not a feature.
        history = joints[np.maximum(0, t-np.array(HISTORY))]
        distance = ((keys-history)**2).sum((-1, -2))
        costs = visual_cost(visual, token, extra)
        logits = -(distance + .15*costs)/.0008
        index = np.exp(logits-logits.max()).mean(axis=0).argmax()
        results.append((int(index), float(costs[index]), float(distance.min())))
    return results


def counts(actual, expected):
    if len(actual) != len(expected):
        raise ValueError('Expected and measured windows differ in length')
    return dict(observations=len(actual),
                refused=sum(cost > 1.8 or dist > 1.5 for _, cost, dist in actual),
                accepted_wrong_key=sum(key != label and cost <= 1.8 and dist <= 1.5
                                       for (key, cost, dist), label in zip(actual, expected, strict=True)),
                initial_cost=actual[0][1], max_cost=max(c for _, c, _ in actual))


def inspect(log_path, extra=None):
    actor = DinoChunks()
    with np.load(log_path, allow_pickle=False) as archive:
        ticks = archive['image_ms']
        masks = ticks % CHUNK == 0
        times = ticks[masks]
        pairs = archive['rgb'][masks]
        joint_pos = archive['qpos'][:, 7:52]
        expected = archive['attention'][times//int(archive['chunk_ms'])].argmax(axis=1).tolist()
    if not np.array_equal(times, np.arange(0, len(joint_pos), CHUNK)):
        raise ValueError('No DINO observation at one of the chunk boundaries')
    report = {}
    for mode in ('clean', 'combined'):
        images = np.stack([crop(corrupt(pair, mode, np.random.default_rng([97504, int(t)])))
                           for t, pair in zip(times, pairs, strict=True)])
        tokens = np.concatenate([actor.encoder(x)[:, -1].half().float().numpy().reshape(len(x), -1)
                                 for x in np.array_split(images, 6)])
        for scenario, frames in [('current', tokens), ('stale_forward', np.repeat(tokens[:1], len(tokens), axis=0)),
                                 ('stale_scan', np.repeat(tokens[1:2], len(tokens), axis=0))]:
            outputs = choices(actor.keys, joint_pos, times, actor.visual_keys, frames, extra)
            if scenario != 'current':
                # Omit reset and initial scan from the stale-view checks.
                results = counts(outputs[2:], expected[2:])
            else:
                results = counts(outputs, expected)
            report[f'{mode}_{scenario}'] = results
            print(mode, scenario, results, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, default=NIGHT / 'demo_v1.npz')
    parser.add_argument('--extra', action='store_true', help='Include the augmented key bank')
    args = parser.parse_args()
    torch.set_num_threads(1)
    extra = None
    if args.extra:
        with np.load(NIGHT / 'keybank/regimes.npz') as data:
            extra = data['extra_keys'].astype(np.float32)
    metrics = inspect(args.log, extra)
    output = NIGHT / ('key_audit_augmented.json' if args.extra else 'key_audit_original.json')
    output.write_text(json.dumps(metrics, indent=2, allow_nan=False))
