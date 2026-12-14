"""Validate complete held-out rollouts and per-update joint learning, keeping refusals in the score."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.night.audit_stream import require
from experiments.transformer.check_student import verify
from experiments.ppo.joint_policy import CAP, JointNet
from experiments.ppo.train_joint import BASE, DEFAULT, frozen, joint_rewards

GROUPS = ('left_arm', 'left_hand', 'right_arm', 'right_hand')


def load_json(path):
    return json.loads(path.read_text())


def checkpoint(folder, step, config):
    path = folder/f'policy_{step:04d}.pt'
    data = torch.load(path, weights_only=True, map_location='cpu')
    require(data['iteration'] == step and data['config'] == config, 'Wrong checkpoint or schedule')
    model = JointNet()
    model.load_state_dict(data['model'])
    require(all(torch.isfinite(p).all() for p in model.parameters()), 'Nonfinite parameters')
    return data['samples'], model.actor[-1].weight.detach(), hashlib.sha256(path.read_bytes()).hexdigest()


def training(folder, config):
    count, previous, _ = checkpoint(folder, 0, config)
    require(count == 0 and not previous.any(), 'Nonzero original action')
    results = []
    for i in range(1, config['updates']+1):
        data = load_json(folder/f'train_{i:04d}.json')
        samples, weight, _ = checkpoint(folder, i, config)
        changed = (weight-previous).reshape(4, 7, -1).abs().amax(dim=(1, 2)).numpy()
        np.testing.assert_array_equal(changed, data['max_weight_change'])
        require((changed > 0).all(), 'An entire limb was not trained')
        rows = data['trials']
        require(len(rows) == config['batch'] and all(r['seed'] == config['seed']+i and
                r['seed'] != config['test_seed'] for r in rows), 'Training/evaluation overlap')
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            require(a['scene'] == b['scene'] and a['index'] == b['index'] and not a['push'] and b['push'],
                    'Mismatched paired reset')
        require(sum(r['transitions'] for r in rows) == data['transitions'] == samples-count,
                'On-policy count mismatch')
        results.append(dict(update=i, samples=samples, reward=data['reward'], completed=data['passed'],
                            attempts=len(rows), kl=data['approx_kl']))
        previous, count = weight, samples
    return results


def test(folder, config, step):
    _, _, sha = checkpoint(folder, step, config)
    hashes = config['frozen']
    models = dict(actor=hashes['out/contact_rl/transformer_01/v3/actor.pt'],
                  vision=hashes['out/contact_rl/transformer_01/vision.pt'], joint_ppo=sha)
    rows = load_json(folder/f'test_{step:04d}.json')
    results = {}
    for row in rows:
        i, mode = row['index'], row['mode']
        key = f'{i:02d}_{mode}'
        require(key not in results and mode in ('clean', 'xy'), 'Duplicate or unknown condition')
        episode = folder/f'test_{step:04d}_{key}'
        checked = verify(episode, config['test_seed'], i, mode, True, models, policy='joint_ppo')
        with np.load(episode/'world.npz', allow_pickle=False) as w:
            log = {k: w[k] for k in ('grip_n', 'mat_n', 'basket_xyz', 'dose', 'pad_n', 'fork_n',
                                     'travel', 'qpos', 'ctrl', 'grinder_xy')}
            if 'station_xy' in w:
                log['station_xy'] = w['station_xy']
            reward = joint_rewards(log, w['force_vectors'], row['steps'], checked['task'])
            np.testing.assert_allclose(reward.sum(), row['return_total'], atol=1e-8, rtol=0.)
            delta = w['joint_delta_rad']
            require(delta.shape == (len(w['waiting']), len(CAP)) and (abs(delta) <= CAP+1e-8).all(),
                    'Residual bounds violated')
            held = np.flatnonzero(w['waiting'])
            np.testing.assert_array_equal(delta[held], delta[held-1])
            maxima = np.max(abs(delta.reshape(-1, 4, 7)), axis=(0, 2))*1000
            if not step:
                require(not delta.any(), 'Nonzero baseline residual')
            else:
                require((maxima > 0.).all(), 'No correction from one of the outputs')
            normal = log['grip_n'].sum(1)
            checked.update(reward=float(reward.sum()), max_correction_mrad=dict(zip(GROUPS, maxima.tolist())),
                           max_squeeze_N=float(normal.max()), mean_active_N=float(normal[normal > .5].mean())
                           if (normal > .5).any() else 0.)
        results[key] = checked
    require(set(results) == {f'{i:02d}_{mode}' for i in range(config['test_pairs']) for mode in ('clean', 'xy')},
            'Incomplete test set')
    return results


def probes(folder, config):
    """Keep the old failure cases and the out-of-distribution probes separate from test."""
    from experiments.feedback.audit_feedback import assess
    from experiments.ppo.joint_disturbance import PROBES
    from experiments.common.policy import OUT
    step = config['updates']
    final = hashlib.sha256((folder/f'policy_{step:04d}.pt').read_bytes()).hexdigest()
    comparison = {}
    for key in ('clean', 'xy'):
        previous = OUT/'grasp_ppo_01/full'
        current = folder/'transfer'/key/f'00_{key}'
        rows = [load_json(dest/'result.json') for dest in
                (previous/(key+'_base'), previous/(key+'_ppo'), current)]
        require(rows[2]['models']['joint_ppo'] == final, 'Different transfer checkpoint')
        for field in ('scene', 'push', 'hand_fault_ms', 'station', 'seed', 'suite', 'fusion'):
            require(rows[0].get(field) == rows[1].get(field) == rows[2].get(field), 'Different transfer reset')
        require(not rows[2].get('grip_policy') and rows[2]['policy'] == 'joint_ppo', 'Unexpected transfer policy')
        metrics = assess(current)
        comparison[key] = dict(base=rows[0]['task_success'], grip=rows[1]['task_success'],
                               joint=metrics['task_success'], failure=rows[2].get('failure'))
    air = load_json(folder/'air/comparison.json')
    require(len(air) == 2*len(PROBES), 'Incomplete impulse study')
    for i, row in enumerate(air):
        index, version = i//2, (0, step)[i % 2]
        dest = folder/'air'/f'{index:02d}_{version:04d}'
        item = load_json(dest/'result.json')
        sha = hashlib.sha256((folder/f'policy_{version:04d}.pt').read_bytes()).hexdigest()
        require(item['models']['joint_ppo'] == sha and row['seed'] == item['seed'] == 957320+index,
                'Wrong impulse policy or seed')
        np.testing.assert_array_equal(PROBES[index], row['impulse'])
        require(row['free_before'] and row['step'] == version, 'Impulse before confirmed pickup')
        require(assess(dest)['task_success'] == row['success'], 'Wrong impulse score')
    return dict(known_cases=comparison, airborne=air)


def check(folder):
    torch.set_num_threads(1)
    config = load_json(folder/'config.json')
    require(config['frozen'] == frozen(), 'Changed frozen inputs')
    train = training(folder, config)
    before, after = [test(folder, config, i) for i in (0, config['updates'])]
    for key in before:
        for field in ('seed', 'fault', 'station_shift_mm', 'station_start_ms'):
            require(before[key][field] == after[key][field], 'Different trial conditions')
    def summary(rows):
        return dict(n=len(rows), passed=sum(r['task'] for r in rows.values()),
                    mean_reward=float(np.mean([r['reward'] for r in rows.values()])),
                    mean_grip_N=float(np.mean([r['mean_active_N'] for r in rows.values()
                                               if r['mean_active_N'] is not None])))
    return dict(training=train, baseline=before, joint=after,
                summary=dict(before=summary(before), after=summary(after)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--probes', action='store_true', help='Verify supplementary probes from pilot 01')
    parser.add_argument('--replay', type=Path, help='One successful rollout directory')
    parser.add_argument('--step', type=int, help='Checkpoint number for an external replay')
    args = parser.parse_args()
    if args.replay:
        from experiments.feedback.audit_feedback import replay
        if args.step is None and not args.replay.name.startswith('test_'):
            parser.error('External rollouts require --step')
        step = args.step if args.step is not None else int(args.replay.name.split('_')[1])
        result = replay(args.replay, student_root=BASE, joint_checkpoint=args.folder/f'policy_{step:04d}.pt')
    else:
        result = check(args.folder)
        if args.probes:
            result.update(probes(args.folder, load_json(args.folder/'config.json')))
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
