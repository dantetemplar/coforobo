"""Verify PPO rollouts, action causality and matched test triplets without training."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from experiments.grip.grip_env import BANK, BEGIN, END, PERIOD, SCENE, JOINTS, TEST, TRAIN, VALID, GripEnv, command_block, sample
from experiments.grip.grip_ppo import FOLDER, GripNet, TEST_SEED, digest, verdict, write


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_trace(path, row, case, net, env, muted):
    with np.load(path, allow_pickle=False) as data:
        w = dict(data)
    n = len(w['ctrl'])
    require(n == row['samples'] and w['measurements'].shape == (n, 5) and 0 < n <= END-BEGIN,
            'Incomplete metrics')
    require(float(w['dt']) == .001 and int(w['period_ms']) == PERIOD, 'Unexpected sampling rate')
    require(all(np.isfinite(v).all() for v in w.values()), 'Invalid numeric trace')
    require(row['case'] == json.loads(json.dumps(asdict(case))), 'Different reset conditions')
    start = env.reset(case)
    if muted:
        start[50:83] = 0.
        require(not w['obs'][:, 50:83].any(), 'Unmuted taxel in control')
    np.testing.assert_array_equal(w['obs'][0], start)
    np.testing.assert_array_equal(w['qpos'][0], env.d.qpos)
    np.testing.assert_allclose(w['qpos'][:, 55]-env.z0, w['measurements'][:, 0], atol=1e-10)
    force = np.zeros((n, 3))
    force[case.impulse_ms:case.impulse_ms+case.duration_ms] = case.force_n
    np.testing.assert_array_equal(force, w['external_N'])
    require(len(w['obs']) == len(w['actions']) == row['decisions'] == (n+PERIOD-1)//PERIOD, 'Action count')
    with torch.no_grad():
        x = torch.from_numpy(w['obs'])
        np.testing.assert_allclose(net.actor(x).numpy(), w['actions'], atol=1e-6, rtol=0.)
    ctrl = env.track.ctrl.copy()
    last = np.zeros(10)
    for i, latent in enumerate(w['actions']):
        block = slice(PERIOD*i, PERIOD*(i+1))
        np.testing.assert_array_equal(w['obs'][i, -10:], last.astype('f'))
        ctrl[block, JOINTS], last = command_block(ctrl[block, JOINTS], last, latent)
    np.testing.assert_array_equal(np.clip(ctrl[:n], *env.m.actuator_ctrlrange.T), w['ctrl'])
    failure = row['failure'] if row['failure'] in ('lost', 'collision') else None
    metrics = verdict(w['measurements'], failure)
    require(all(row[k] == v for k, v in metrics.items()), 'Physical score mismatch')
    require(abs(w['rewards'].sum()-row['reward']) < 1e-8, 'Return mismatch')
    return w


def replay(env, case, log, muted):
    """Recompute sensors and physics from the initial conditions and saved commands."""
    env.reset(case)
    m, d = env.m, env.d
    worst, sensor_error = 0., 0.
    for i, control in enumerate(log['ctrl']):
        worst = max(worst, float(np.max(np.abs(d.qpos-log['qpos'][i]))))
        if i % PERIOD == 0:
            if i:
                env.pressure = env.skin.sample(d)[0]
            env.offset = i
            obs = env.observe()
            if muted:
                obs[50:83] = 0.
            sensor_error = max(sensor_error, float(np.max(abs(obs-log['obs'][i//PERIOD]))))
            _, env.last = command_block(env.track.ctrl[i:i+PERIOD, JOINTS], env.last,
                                        log['actions'][i//PERIOD])
        d.xfrc_applied[env.tool.id, :3] = log['external_N'][i]
        d.ctrl[:] = control
        mj.mj_step(m, d)
    require(not d.warning.number.any() and max(worst, sensor_error) < 1e-8, 'Sensor/physics replay mismatch')
    return dict(steps=len(log['ctrl']), qpos_max_error=worst, obs_max_error=sensor_error)


def compare(base, policy, muted):
    methods = [base, policy, muted]
    both = [i for i in range(len(base)) if base[i]['success'] and policy[i]['success']]
    def mean(rows, key, ids):
        return round(float(np.mean([rows[i][key] for i in ids])), 4) if ids else None
    return dict(n=len(base), successes=[sum(r['success'] for r in rows) for rows in methods],
                wins=sum(b['success'] and not a['success'] for a, b in zip(base, policy, strict=True)),
                losses=sum(a['success'] and not b['success'] for a, b in zip(base, policy, strict=True)),
                shared_successes=len(both),
                shared_mean_squeeze_N=[mean(rows, 'final_mean_N', both) for rows in [base, policy]],
                shared_mean_tilt_deg=[mean(rows, 'tilt_deg', both) for rows in [base, policy]],
                shared_mean_slip_mm=[mean(rows, 'slip_mm', both) for rows in [base, policy]],
                max_contact_N=[max(r['peak_N'] for r in rows) for rows in methods],
                mean_reward=[mean(rows, 'reward', range(len(rows))) for rows in methods])


def check(folder):
    torch.set_num_threads(1)
    config = json.loads((folder/'config.json').read_text())
    require(config['test_seed'] == TEST_SEED and digest(SCENE) == config['scene'], 'Unexpected scene or split')
    require(len(set(TRAIN+VALID+TEST)) == len(TRAIN+VALID+TEST), 'Source leakage')
    for source in TRAIN+VALID+TEST:
        require(digest(BANK/source/'world.npz') == config['sources'][source], 'Reference track changed')
    step = config['updates']
    total = 0
    for k in range(1, step+1):
        batch = json.loads((folder/f'train_{k:04d}.json').read_text())
        total += sum(r['decisions'] for r in batch['rows'])
        require(all(r['case']['source'] in TRAIN for r in batch['rows']) and total == batch['samples'],
                'Training split or transition count')
    env = GripEnv()
    groups, replays = [], {}
    for number, mute in [(0, False), (step, False), (step, True)]:
        net = GripNet().eval()
        checkpoint = torch.load(folder/f'policy_{number:04d}.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(checkpoint['model'])
        require(checkpoint['samples'] == (total if number else 0), 'Checkpoint count mismatch')
        tag = f'test_{number:04d}'+('_muted' if mute else '')
        rows = json.loads((folder/(tag+'.json')).read_text())['rows']
        require(len(rows) == 52, 'Missing attempts')
        for i, row in enumerate(rows):
            case = sample(TEST_SEED, i, TEST, push=i < 32, nominal=i >= 48)
            log = check_trace(folder/f'{tag}_{i:03d}.npz', row, case, net, env, mute)
            if not number:
                require(not log['actions'].any(), 'Baseline is not a zero residual')
            if i in (0, 32, 48):
                replays[f'{tag}_{i}'] = replay(env, case, log, mute)
        groups.append(rows)
    result = dict(episodes=step*config['batch'], transitions=total, models=['base', 'ppo', 'ppo_no_touch'],
                  replays=replays, checkpoint=digest(folder/f'policy_{step:04d}.pt'))
    for name, sl in [('impulse', slice(32)), ('random_static', slice(32, 48)), ('nominal', slice(48, 52)),
                     ('random_all', slice(48))]:
        result[name] = compare(*(rows[sl] for rows in groups))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = check(args.folder)
    if args.output:
        write(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))
