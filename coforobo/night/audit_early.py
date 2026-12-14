"""Independent full replay of the first preselected early-relief push, not a new trial."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_stream import audit, require
from coforobo.night.dual_load import EARLY_DIR, EARLY_SEED, config, verdict, wrist_servo
from coforobo.night.force_audit import ForceTrace


def check(directory=EARLY_DIR):
    from coforobo.night.night_trial import condition
    from torch import set_num_threads
    set_num_threads(1)
    episode = directory / 'first_push_episode.npz'
    row = json.loads((directory / '00_push_early.json').read_text())
    require(all(row[k] == v for k, v in config(0, 'push', 'early', EARLY_SEED).items()),
            'Unexpected early demo condition')
    contact_file = directory / '00_push_early.npz'
    score = verdict(row, contact_file)
    require(score == row['score'] and score['dual'], 'Demo does not pass both load checks')
    scene, impulse = condition(EARLY_SEED, 0, 'push')
    with np.load(episode, allow_pickle=False) as log:
        np.testing.assert_array_equal(log['truth'], scene)
        np.testing.assert_array_equal(log['disturbance'], impulse)
    trace = ForceTrace()
    result = audit(episode, 'stream_v1', forces=trace, servo_factory=lambda robot: wrist_servo(robot, 'early'))
    with np.load(contact_file, allow_pickle=False) as data:
        np.testing.assert_allclose(trace.normal, data['normal'], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(trace.measured, data['measured'], atol=1e-8, rtol=0.)
        result['max_relief_mm'] = float(data['relief_mm'].max())
    result['forces'] = trace.summary()
    for key in ('fork', 'button'):
        require(result['forces'][key] == score[key], 'Load summary mismatch')
    require(result['delay_ms'] > 0, 'Correction was not after push')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=EARLY_DIR)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(check(args.directory), indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(text)
    print(text)
