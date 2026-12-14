"""Frozen-policy counterfactual: substitute only post-impulse GRU crops, keep DINO and robot live."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.policies.stream_net import stereo_patch
from experiments.common.feedback_trial import trial
from experiments.ppo.progress import paired


class Control:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as w:
            if w['interrupted'] or 'disturbance' in w:
                raise ValueError('Expected complete stationary control')
            self.pose = w['truth']
            self.crops = {int(t): stereo_patch(pair) for t, pair in zip(w['image_ms'], w['rgb'], strict=True)}
        self.observed, self.used, self.times = [], [], []

    def install(self, actor, pose, push):
        np.testing.assert_array_equal(self.pose, pose)
        live = actor.residual_pixels

        def substitute(rgb):
            # Timestamp used only to align recorded sensor samples, not fed to the actor.
            t = len(actor.log)*actor.decision_ms
            observed = live(rgb)
            pixels = self.crops[t] if t > push[0] else observed
            self.times.append(t)
            self.observed.append(observed)
            self.used.append(pixels)
            return pixels

        actor.residual_pixels = substitute


def probe(folder):
    rows = [json.loads((folder/s/'result.json').read_text()) for s in ('push', 'stationary')]
    result = paired(rows)
    for r in rows:
        info = json.loads((folder/r['suite']/'replay.json').read_text())
        if info['max_latent'] != 0. or not r['fusion']:
            raise ValueError('Expected replayed base policy with zero residual')
    p = rows[0]
    control = Control(folder/'stationary/world.npz')
    trial((folder, p['index'], 'push', True, 'substitution'), seed=p['seed'], gru_control=control)
    dest = folder/'substitution'
    row = json.loads((dest/'result.json').read_text())
    if row['push'] != p['push'] or row['scene'] != p['scene']:
        raise ValueError('Mismatched counterfactual')
    t = int(p['push'][0])
    with np.load(folder/'push/world.npz') as live, np.load(dest/'world.npz') as sham:
        drift = float(abs(live['ctrl'][:t]-sham['ctrl'][:t]).max())
        np.testing.assert_array_equal(live['disturbance'], sham['disturbance'])
    delta = np.any(np.asarray(control.observed) != control.used, axis=(1, 2, 3))
    first = int(np.asarray(control.times)[delta][0])
    if first <= t or drift > 1e-6:
        raise ValueError(f'Unmatched inputs: {drift=}, {first=}')
    np.savez_compressed(dest/'gru.npz', ms=control.times, observed=control.observed, used=control.used)
    result.update(pre_push_command_drift_rad=drift, first_changed_frame_ms=first,
                  substituted_task_success=row['task_success'], substituted_failure=row.get('failure'),
                  substituted_correction_ms=row['adaptation']['correction_ms'])
    with (folder/'comparison.json').open('x') as out:
        json.dump(result, out, indent=2)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    probe(parser.parse_args().folder)
