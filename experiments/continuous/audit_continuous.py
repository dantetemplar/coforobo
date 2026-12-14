"""Reconstruct sensor-to-goal decisions, commands and full H2 state. No teacher actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.feedback.air_feedback import Feedback
from experiments.common.cell_teacher import save
from experiments.continuous.continuous import Continuous
from experiments.common.held_press import HeldCell
from experiments.paired.paired_lift import issue, score, trace
from experiments.paired.paired_scene import PREFIX, look
from experiments.common.press_cell import Station


def verify(folder, path, *, gpu=False, reflex=None):
    info = json.loads((folder/'result.json').read_text())
    if info['actor'] != digest(path) or not info['success'] or info['blind'] or info['donor'] or info.get('mute'):
        raise ValueError('Expected a complete live trial and the correct model')
    if info['reflex'] != (digest(reflex) if reflex else None):
        raise ValueError('Different fast policy')
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    np.testing.assert_array_equal(w['live'], w['rgb'])
    cfg = Station.from_record(info['domain'])
    m, bed = cfg.build()
    prefix = look(m)
    c = HeldCell(cfg, m, bed, prefix[0])
    policy = Continuous(path, gpu=gpu)
    if reflex:
        fast = Feedback(np.load(reflex)['weights'])
        base = c.command

        def corrected(desired, speed):
            value = base(desired, speed)
            pkt = c.controller.history[-1][0]
            return fast.apply(value, pkt.touch[0], pkt.tau[31:38])
        c.command = corrected
    issue(c, prefix[:, c.pos])
    if len(w['rgb']) != 63 or len(w['ctrl']) != PREFIX+6300:
        raise ValueError('Incomplete episode')
    commands = []
    for i, stereo in enumerate(w['rgb']):
        tick = i*100+PREFIX
        sensor = c.controller.history[tick-cfg.lag_ms][0]
        pressure = np.stack([r[0].touch for r in c.controller.history[tick-cfg.lag_ms-39:tick-cfg.lag_ms+1]])
        commands.append(policy.act(stereo, sensor, pressure.mean(0)))
        # Force the recorded targets for the independent servo replay; check
        # the policy's own recomputed targets separately below.
        for k in range(tick, tick+100):
            if info['push']:
                start, duration, fx, fy = info['push']
                c.data.xfrc_applied[m.body('basket').id, :2] = (fx, fy) if start <= k < start+duration else 0.
            issue(c, w['desired'][k:k+1])
    actual = trace(c)
    stats = score(actual)
    if any(v != info[k] for k, v in stats.items()):
        raise ValueError('Physical verdict differs')
    errors = {k: float(abs(v-w[k]).max()) for k, v in actual.items()}
    errors['desired'] = float(abs(np.vstack(commands)-w['desired'][PREFIX:]).max())
    errors['end_qpos'] = float(abs(c.data.qpos-w['end_qpos']).max())
    errors['end_qvel'] = float(abs(c.data.qvel-w['end_qvel']).max())
    if reflex:
        errors['feedback'] = float(abs(fast.trace-w['feedback']).max())
    if not np.isfinite(list(errors.values())).all() or errors['desired'] > 1e-5 or any(
            value > 1e-8 for key, value in errors.items() if key != 'desired'):
        raise ValueError(errors)
    return dict(steps=len(actual['ctrl']), stereo=len(commands), max_errors=errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('path', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--reflex', type=Path)
    args = p.parse_args()
    result = verify(**vars(args))
    save(args.folder/'replay.json', result)
    print(result)
