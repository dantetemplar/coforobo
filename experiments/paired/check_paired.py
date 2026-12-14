"""Independent physical and sensor replay for the matched lift and recovery experiments."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.dex3 import Dex3Skin
from experiments.paired.paired_lift import score
from experiments.paired.paired_images import camera, sensor_noise, state_from
from experiments.paired.paired_policy import Policy
from experiments.paired.paired_scene import EXPOSURE, N, PREFIX, look, station
from experiments.paired.regrasp_policy import Actor, MODES
from experiments.paired.regrasp_study import DECIDE, TEST, TRAIN, DURATION, PULSE
from experiments.common.proprio import SensorBus
from experiments.common.cell_view import Eyes
from experiments.common.held_press import HeldCell


def integrate(m, log, *, lag=None):
    d = mj.MjData(m)
    d.qpos[7:52] = look(m)[0, 7:52]
    q, u = log['qpos'], log['ctrl']
    if q.shape != (len(u), m.nq) or not np.isfinite(u).all():
        raise ValueError('Bad control record')
    actual = np.empty_like(q)
    start = PREFIX+PULSE
    stop = PREFIX+DECIDE
    bus, skin = SensorBus(m), Dex3Skin(m)
    stream = []
    for i, command in enumerate(u):
        actual[i] = d.qpos
        if lag and i in (start, start+DURATION):
            d.xfrc_applied[m.body('basket').id, :3] = log['applied_N'] if i == start else 0.
        mj.mj_step1(m, d)
        observe = lag and stop-lag-400 <= i <= stop-lag
        if observe and i > stop-lag-400:
            p = bus.read(d.sensordata)
            stream.append(np.concatenate([p.q[31:38], p.dq[31:38], p.tau[31:38], p.touch[0]]))
        d.ctrl[:] = command
        mj.mj_step2(m, d)
        if observe:
            bus.latch(d.sensordata, skin.sample(d))
    if d.warning.number.any() or not np.isfinite(actual).all():
        raise ValueError('Unstable replay')
    np.testing.assert_allclose(actual, q, atol=1e-8, rtol=0.)
    bins = np.asarray(stream).reshape(20, 20, 54).mean(1).astype('f') if lag else None
    return float(abs(actual-q).max()), bins


def check_pair(root, index, vision, blind, bank):
    folder = root/'test'/f'{index:02d}'
    info = json.loads((folder/'results.json').read_text())
    if info['policy'] != digest(root/'actor.npz') or len(info['cases']) != 6:
        raise ValueError('Unknown policy or incomplete pair')
    with np.load(folder/'observations.npz') as data:
        for name in ('state', 'robot_prefix', 'ctrl_prefix'):
            np.testing.assert_array_equal(*data[name])
        rgb, states = data['rgb'], data['state']
    result = []
    for side in (0, 1):
        cfg = station(info['seed'], 2*index+side)
        m, bed = cfg.build()
        intro = look(m)
        cell = HeldCell(cfg, m, bed, intro[0])
        for goal in intro:
            if cell.step(goal):
                raise ValueError('Invalid prefix')
        state = sensor_noise(cfg.seed, state_from(cell, cfg.lag_ms))
        np.testing.assert_array_equal(state, states[side])
        eyes = Eyes(m)
        try:
            frame = camera(eyes, cell.trace['qpos'][EXPOSURE], bed, cfg, cfg.seed)
        finally:
            eyes.close()
        # EGL roundoff can change individual quantized JPEG blocks. Check
        # re-rendered pixels AND decisions, then reconstruct logits from the recording.
        difference = abs(frame.astype(float)-rgb[side])
        if difference.mean() > .15 or difference.max() > 15:
            raise ValueError(f'Stereo mismatch: {difference.mean()}, {difference.max()}')
        rendered_choice = int(vision.logits(state, frame).argmax())
        for mode, logits in [('live', vision.logits(state, rgb[side])), ('swapped', vision.logits(state, rgb[1-side])),
                             ('blind', blind.logits(state))]:
            row, = [v for v in info['cases'] if v['side'] == side and v['variant'] == mode]
            np.testing.assert_allclose(row['logits'], logits, rtol=1e-5, atol=1e-5)
            if int(logits.argmax()) != row['action']:
                raise ValueError('Motor choice changed')
            record = dict(side=side, mode=mode, action=row['action'], success=row['success'], failure=row['failure'])
            if mode == 'live':
                if rendered_choice != row['action']:
                    raise ValueError('Re-rendering changed the selected action')
                record.update(render_max=float(difference.max()), render_mae=float(difference.mean()))
                with np.load(folder/f'{side}_live.npz') as src:
                    w = dict(src)
                targets = np.vstack((intro[:, cell.pos], bank[row['action']]))[:len(w['ctrl'])]
                if 'schema' in w:
                    np.testing.assert_array_equal(w['desired'], targets)
                else:
                    # Legacy short-branch dumps mislabeled command velocity as desired.
                    # Check its exact derivative, never use that field as a position label.
                    np.testing.assert_array_equal(w['desired'], np.diff(targets, axis=0, prepend=targets[:1])/.001)
                record['qpos_error'], _ = integrate(m, w)
                if score(w, row['failure'])['success'] != row['success']:
                    raise ValueError('Lift outcome changed')
            result.append(record)
    return dict(pair=index, cases=result, prefix_equal=True, changed_pixels=info['rgb_changed'])


def check_contact(root, route, actor):
    folder = root/'contact_test'/str(route)
    info = json.loads((folder/'results.json').read_text())
    cfg = station(info['seed'], route)
    m, _ = cfg.build()
    all_features = np.load(folder/'input.npz')['features']
    out = []
    for i, sign in enumerate((-1, 0, 1)):
        cases = {v['mode']: v for v in info['rows'] if v['sign'] == sign}
        observed = all_features[i]
        modeled = actor(observed)
        for mode in MODES:
            if cases[mode]['choice'] != modeled[mode]:
                raise ValueError('Decision mismatch')
        if cases['unmodified']['choice'] != 0:
            raise ValueError('Unexpected open-loop response')
        # Same command means one physical branch, not multiple independent trials.
        records = {}
        for case in cases.values():
            if case['success'] and case['file'] not in records:
                with np.load(folder/case['file']) as src:
                    w = dict(src)
                error, features = integrate(m, w, lag=cfg.lag_ms)
                np.testing.assert_allclose(features, observed, atol=1e-6, rtol=0.)
                if np.linalg.norm(w['applied_N']) > 0. and not sign:
                    raise ValueError('Unexpected pulse')
                if abs(np.linalg.norm(w['applied_N'])-abs(sign)*info['force_N']) > 1e-6:
                    raise ValueError('Wrong pulse')
                records[case['file']] = error
        out.append(dict(sign=sign, route=route, cases=list(cases.values()), errors=records))
    return out


def check(root):
    vision, blind = [Policy(root/'actor.npz', vision=x) for x in (True, False)]
    bank = np.load(root/'bank.npz')['goals']
    pairs = []
    for k in range(N//2):
        pairs.append(check_pair(root, k, vision, blind, bank))
        print('checked pair', k, flush=True)
    if set(TRAIN) & set(TEST):
        raise ValueError('Training and test routes must be disjoint for contact')
    actor = Actor(root/'regrip/actor.npz')
    tests = []
    for route in TEST:
        tests.extend(check_contact(root, route, actor))
        print('checked recovery', route, flush=True)
    lift = {mode: sum(r['success'] for pair in pairs for r in pair['cases'] if r['mode'] == mode)
            for mode in ('live', 'swapped', 'blind')}
    recovery = {mode: [sum(r['success'] for t in tests if bool(t['sign']) == disturbed
                           for r in t['cases'] if r['mode'] == mode) for disturbed in (False, True)]
                for mode in (*MODES, 'unmodified')}
    save(root/'checked.json', dict(lift=lift, quiet_then_slip=recovery, visual_pairs=pairs, stress=tests))
    print(lift, recovery)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    check(parser.parse_args().root)
