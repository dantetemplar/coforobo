"""Verify expert corrections against original controls and packets; export only causal IL inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.paired.check_paired import integrate
from experiments.paired.paired_scene import PREFIX, look, station
from experiments.paired.regrasp_study import DECIDE, TRAIN, correction


def trace_targets(model, goals, row, clip):
    start = PREFIX+DECIDE
    issued = np.vstack([look(model)[:, 7:52], goals[:DECIDE], correction(model, goals, row['choice'])])
    if len(issued) != len(clip['ctrl']):
        raise ValueError('Mismatched executed path')
    suffix = issued[start:]
    if 'schema' not in clip:
        # The first diagnostic dumps used the controller speed slot (7), not
        # target slot (6). Do not train on that field. Verify every derivative.
        derivative = np.diff(issued[start-1:], axis=0)/.001
        np.testing.assert_array_equal(clip['desired'], derivative)
    else:
        np.testing.assert_array_equal(clip['desired'], suffix)
    if not np.isfinite(issued).all() or abs(np.diff(issued, axis=0)).max() > .004:
        raise ValueError('Invalid motion')
    return suffix


def export(root, dest, routes):
    if not set(routes) <= set(TRAIN):
        raise ValueError('Held-out family in training')
    bank = np.load(root/'bank.npz')['goals']
    for route in routes:
        folder = root/'teach'/str(route)
        episode = json.loads((folder/'results.json').read_text())
        cfg = station(episode['seed'], route)
        m, _ = cfg.build()
        inputs = np.load(folder/'input.npz')['features']
        accepted, chunks, labels, features = [], [], [], []
        for row, obs in zip(episode['rows'], inputs, strict=True):
            if not row['success']:
                continue
            if row['mode'] != 'teacher' or row['label'] != row['choice']:
                raise ValueError('Not a teacher command')
            with np.load(folder/row['file']) as src:
                clip = dict(src)
            targets = trace_targets(m, bank[route], row, clip)
            error, measured = integrate(m, clip, lag=cfg.lag_ms)
            np.testing.assert_allclose(measured, obs, atol=1e-6, rtol=0.)
            features.append(obs)
            chunks.append(targets)
            labels.append(row['choice'])
            accepted.append(dict(samples=len(targets), source=row['file'], qpos_error=error,
                                 max_feature_error=float(abs(measured-obs).max())))
        out = dest/str(route)
        out.mkdir(exist_ok=False, parents=True)
        with (out/'data.npz').open('xb') as f:
            np.savez_compressed(f, sensors=features, labels=labels, desired=np.concatenate(chunks),
                                offsets=np.r_[0, np.cumsum([len(x) for x in chunks])],
                                previous=bank[route, DECIDE-1])
        save(out/'audit.json', dict(route=route, records=accepted, sha256=digest(out/'data.npz')))
        print(route, accepted, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('routes', type=int, nargs='+')
    args = p.parse_args()
    export(args.root, args.dest, args.routes)
