"""Measure teacher-forced full joint error, input dependence and independent physical outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.night.audit_stream import require
from experiments.transformer.attn_actor import TransformerActor
from experiments.transformer.attn_net import ActionTransformer
from experiments.transformer.check_student import verify
from experiments.common.policy import OUT


@torch.no_grad()
def probe(root):
    with np.load(root.parent/'examples.npz') as data:
        x = torch.from_numpy(data['valid_x'])
        query = data['valid_chunk'] >= 0
        waiting = data['valid_hold']
        sources = list(data['valid_sources'])
        require(not set(sources).intersection(data['train_sources']), 'Overlap')
    model = torch.load(root/'actor.pt', map_location='cpu', weights_only=True)
    net = ActionTransformer().eval()
    net.load_state_dict(model['net'])
    hidden, logits = net(x)
    changes = {}
    for key, sl in [('q', slice(45)), ('dq', slice(45, 90)), ('tau', slice(90, 135)),
                    ('imu', slice(135, 155)), ('touch', slice(155, 221)), ('targets', slice(221, 266)),
                    ('visual_history', slice(266, 272)), ('hand_error', slice(272, 279)),
                    ('body_packet', slice(221))]:
        masked = x.clone()
        masked[:, :, sl] = net.mean[sl]
        state, brake = net(masked)
        changed = (hidden[query].sign() != state[query].sign()).any(1)
        changes[key] = dict(changed_motor_codes=int(changed.sum()),
                            changed_wait=int(((logits > 0) != (brake > 0)).sum()))
    # Reconstruct the student's reference from *teacher-forced* histories, visual
    # features and advance/hold decisions. No claim of closed-loop equivalence.
    errors = []
    for i, source in enumerate(sources):
        folder = OUT/source
        with np.load(folder/'world.npz') as w, np.load(folder/'telemetry.npz') as t:
            codes = w['motor_codes']
            target = t['desired']
        actor = TransformerActor(root)
        actions = []
        for k, code in enumerate(codes):
            j = i*len(codes)+k
            if waiting[j]:
                chunk = np.tile(actor.last, (100, 1))
                actor.increment.fill(0.)
            else:
                chunk = actor.decode(hidden[j], code)
            actions.append(chunk)
            actor.last = chunk[-1]
        errors.append(np.abs(np.concatenate(actions)-target))
    err = np.concatenate(errors)
    return dict(validation=len(x), motor_queries=int(query.sum()), hold_errors=int(((logits.numpy()>0) != waiting).sum()),
                forced_mae_rad=float(err.mean()), forced_peak_rad=float(err.max()),
                forced_moving_axes_mae_rad=float(err[:, np.r_[15, 17:38]].mean()), mask_effects=changes)


def physical(root, split, seed, count, modes):
    paths = {'actor': root/'actor.pt', 'vision': root.parent/'vision.pt'}
    weights = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in paths.items()}
    return [verify(root/split/f'{i:02d}_{mode}', seed, i, mode, True, weights, policy='transformer')
            for i in range(count) for mode in modes]


def matched(root, trials):
    weights = {k: hashlib.sha256((OUT/'student_01'/(k+'.pt')).read_bytes()).hexdigest()
               for k in ('visual', 'pickup', 'hand')}
    pairs = []
    for row in trials:
        i, mode = row['index'], row['mode']
        folder = root.parent/'matched'/f'{i:02d}_{mode}'
        teacher = verify(folder, row['seed'], i, mode, True, weights)
        for field in ('station_start_ms', 'station_shift_mm', 'fault'):
            require(teacher[field] == row[field], 'Different plant conditions')
        pairs.append(dict(index=i, mode=mode, student=teacher['task'], transformer=row['task'],
                          student_failure=teacher['failure'], transformer_failure=row['failure']))
    return pairs


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--dev', action='store_true')
    p.add_argument('--test', action='store_true')
    p.add_argument('--matched', action='store_true')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    report = dict(offline=probe(args.root))
    if args.dev:
        report['dev'] = physical(args.root, 'dev', 318746, 2, ('clean', 'xy'))
    if args.test or args.matched:
        report['test'] = physical(args.root, 'test', 975043, 4, ('clean', 'xy'))
    if args.matched:
        report['paired'] = matched(args.root, report['test'])
    if args.output:
        with args.output.open('x') as out:
            json.dump(report, out, indent=2, allow_nan=False)
    print(json.dumps(report, allow_nan=False))
