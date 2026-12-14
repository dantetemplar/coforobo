"""Reconstruct all 66 tactile inputs and all motor controls of the first live run."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_stream import audit
from coforobo.night.force_audit import ForceTrace
from coforobo.world.h2_servo import Servo
from experiments.common.dex3 import Dex3Skin
from experiments.common.policy import EARLY
from experiments.feedback.tactile_trial import FOLDER
from experiments.feedback.touch import TouchPolicy


class SensorReplay(ForceTrace):
    def __init__(self):
        super().__init__()
        self.skin = Dex3Skin(self.model)
        self.signals = [np.zeros((2, 33))]

    def sample(self, data, fork_n, pad_n):
        super().sample(data, fork_n, pad_n)
        self.signals.append(self.skin.sample(data))


def verify(folder):
    trace = SensorReplay()
    with np.load(folder/'00_push_touch.hand.npz', allow_pickle=False) as data:
        cells, requests = data['cells_N'], data['requests']
        measured = data['vectors']
    if cells.shape != (28200, 2, 33):
        raise ValueError('Bad hand recording')
    # The servo receives 1 ms old tactile inputs only. The force replay
    # recomputes them separately from motor commands and the external impulse.
    policy = TouchPolicy(iter(cells).__next__)
    results = audit(folder/'00_push_touch.episode.npz', 'stream_v1', forces=trace,
                    servo_factory=lambda model: Servo(model, EARLY.cap_mm, observer=policy))
    np.testing.assert_allclose(trace.signals[:-1], cells, atol=1e-8, rtol=0.)
    np.testing.assert_allclose(policy.requests, requests, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(trace.measured, measured, atol=1e-8, rtol=0.)
    # Compare demand with the same encoder inputs, not with a different rollout.
    delta = (requests[:, 1]-requests[:, 0])*EARLY.cap_mm
    changed = np.flatnonzero(delta > 1e-8)
    if not len(changed):
        raise ValueError('No tactile contribution')
    results.update(forces=trace.summary(), first_tactile_update_ms=int(changed[0]),
                   updates=len(changed), max_extra_demand_mm=float(delta.max()),
                   max_taxel_difference_N=float(np.max(np.abs(trace.signals[:-1]-cells))),
                   active_ids=[np.flatnonzero(hand.max(0)).tolist() for hand in cells.transpose(1, 0, 2)])
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    text = json.dumps(verify(args.folder), indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(text)
    print(text)
