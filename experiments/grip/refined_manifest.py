"""Bind paired development plans and nested learned inputs, not an acceptance registration."""
import argparse
from pathlib import Path

import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load


def verify(root,series):
    paths = set()
    plans = []
    for i,hand in enumerate(('openplus1','bothplus1')):
        plan = root/f'{series}{i}_plan.json'
        cfg = load(plan)
        plans.append(cfg)
        if (cfg['split']!='paired development' or not cfg['no_retries'] or cfg['hand']!=hand or
                cfg['name']!=f'{series}{i}_' or cfg['version']!='field9' or cfg['wrist']!='wrist7' or
                cfg.get('visual','visual1')!='visual1'):
            raise ValueError('Different development plan')
        handpath = root/hand/'hand.pt'
        state = torch.load(handpath,weights_only=True,map_location='cpu')
        expected = dict(pressure=root/'griptime3/hand.pt',digits=root/'open3/pad.pt',
                        palm=root/'palmnet2/palm.pt' if i else None)
        if state['layout']!='continuous-refinement-1' or set(state)!={'layout',*expected}:
            raise ValueError('Unexpected learned inputs')
        for name,path in expected.items():
            if path is not None:
                paths.add(path)
                if state[name]!={'file':str(path),'sha256':digest(path)}:
                    raise ValueError('Changed input weights')
            elif state[name] is not None:
                raise ValueError('Unexpected palm network')
        check = root/f'refcheck{i}.json'
        parity = load(check)
        if (parity['hand']!=digest(handpath) or parity['wrist']!=digest(root/'wrist7/wrist.pt')
                or parity['exact']!=60039 or parity['restart']!=[40954,48099,56745]
                or parity['max_slew']>.004 or parity['digits']['first_ms'] is None
                or bool(parity['arm']['nonzero'])!=bool(i)):
            raise ValueError('Missing fixed-input check')
        paths.update([plan,handpath,check])
    seeds = plans[0]['seeds']
    if seeds!=plans[1]['seeds'] or not seeds or len(set(seeds))!=len(seeds) or not all(0<=s<10**9 for s in seeds):
        raise ValueError('Different or reserved development scenes')
    pressure = torch.load(root/'griptime3/hand.pt',weights_only=True,map_location='cpu')
    base = root/'fine8/hand.pt'
    if pressure['base_hash']!=digest(base) or pressure['base']!=str(base):
        raise ValueError('Different inner pressure network')
    paths.update([base,root/'field9/actor.pt',root/'visual1/visual.npz',root/'wrist7/wrist.pt',
                  root.parent.parent/'wbc_pickup_h2.xml'])
    paths.update(Path(p) for p in (
        'experiments/stable/run_stable.py',
        'experiments/stable/stable_actor.py',
        'experiments/stable/stable_net.py',
        'experiments/stable/stable_sight.py',
        'experiments/stable/late_net.py',
        'experiments/common/cell_env.py',
        'experiments/common/cell_view.py',
        'experiments/grip/history_motor.py',
        'experiments/grip/grasp_motor.py',
        'experiments/grip/pair_feedback.py',
        'experiments/grip/palm_feedback.py',
        'experiments/grip/pad_feedback.py',
        'experiments/grip/refined_hand.py',
        'experiments/common/compress_net.py',
        'experiments/grip/fine_features.py',
        'experiments/grip/loaded_servo.py',
        'experiments/common/support_net.py',
        'experiments/feedback/audit_hands.py',
        'experiments/common/carry_data.py',
        'experiments/common/proprio.py'))
    return dict(scope='paired development inputs only',seeds=seeds,inputs={str(p):digest(p) for p in sorted(paths)})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.series)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Changed paired inputs')
    else:
        if any((args.root/f'{args.series}{j}_{i}').exists() for j in range(2) for i in range(len(result['seeds']))):
            raise ValueError('Expected untouched trial paths')
        save(args.dest,result)
    print(len(result['inputs']),'development inputs',result['seeds'])
