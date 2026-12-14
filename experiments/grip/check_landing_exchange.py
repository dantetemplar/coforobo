"""Verify left-only sensor interventions by replay of both causal servos."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.grip.landing_exchange import KEYS
from experiments.grip.landing_pair import drive,metrics
from experiments.grip.landing_response import MODES,frozen
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.train_support import landmarks


def verify(root,folder):
    info = load(folder/'source.json')
    stats = load(folder/'results.json')
    wrist = root/'wrist7/wrist.pt'
    c,servo,previous,goals,source,tick = branch(Path(info['checkpoint']),wrist)
    if (info['autonomous'] or info['seed']!=c.domain.seed or c.domain.seed>=10**9 or
            tick!=34200 or info['wrist']!=digest(wrist) or info['world']!=digest(source/'world.npz') or
            info['source']!=str(source) or info['hand']!=load(source/'initial.json')['hand'] or
            list(stats)!=[*MODES,'repeat'] or stats['live']!=stats['repeat']):
        raise ValueError('Different intervention or weights')
    nominal = drive(goals,landmarks(root),tick-c.domain.rgb_lag_ms)
    count,at = info['recorded'],info['at']
    with np.load(source/'world.npz') as data:
        ref = {k:data[k][tick:tick+count] for k in (*KEYS,'nominal','desired')}
    support = (ref['heel_n']>.1)|(ref['base_n']>.5)
    if not support.any() or int(support.argmax())!=at or count!=min(len(nominal),len(goals)):
        raise ValueError('Different contact boundary')
    records = {}
    for key in (*MODES,'repeat'):
        mode = 'live' if key=='repeat' else key
        path = folder/(key+'.npz')
        pair = copy.deepcopy(servo)
        last = previous
        with np.load(path) as data:
            trace = dict(data)
        n = len(trace['qpos'])
        np.testing.assert_array_equal(trace['nominal'],nominal[:n])
        prefix = count if mode=='live' else at+1
        for k,expected in ref.items():
            np.testing.assert_array_equal(trace[k][:prefix],expected[:prefix])
        predicted = []
        for i,base in enumerate(nominal[:n]):
            if i==at:
                held = last
            obs = last if i<at else frozen(last,held,mode)
            desired = pair.left.correct(base,obs)
            raw = pair.right.correct(base,last)
            desired[31:38] = raw[31:38]
            desired[[39,42]] = raw[[39,42]]
            predicted.append(desired)
            last = Packet(**{k:trace[k][i] for k in Packet.__annotations__})
        np.testing.assert_array_equal(predicted,trace['desired'])
        if abs(np.diff(trace['desired'],axis=0)).max()>.004:
            raise ValueError('Excess slew')
        actual = metrics(trace,stats[key]['failure'],min(n,count))
        if (any(stats[key][k]!=v for k,v in actual.items()) or
                stats[key]['min_grip_recorded_N']!=float(trace['grip_n'][:count].min()) or
                stats[key]['both_at_recorded_end']!=bool(n>=count and trace['base_n'][count-1]>.5
                                                         and trace['heel_n'][count-1]>.1)):
            raise ValueError('Different landing statistics')
        records[key] = dict(exact=n,hash=digest(path),**stats[key])
    print(folder.name,[(k,v['exact'],v['stable'],v['both_at_recorded_end']) for k,v in records.items()],flush=True)
    return dict(seed=info['seed'],initial=digest(folder/'source.json'),records=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = [verify(args.root,args.root/f'helex{i}') for i in range(13,17)]
    if len(set(r['seed'] for r in rows))!=4:
        raise ValueError('Repeated training reset')
    report = dict(autonomous=False,scope='selected failed landings only; diagnostic extension',rows=rows)
    if args.check:
        if load(args.dest)!=report:
            raise ValueError('Changed landing comparison')
    else:
        save(args.dest,report)
