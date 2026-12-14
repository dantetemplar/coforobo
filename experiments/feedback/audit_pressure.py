"""Rebuild the local right-hand ablation. No physical or full-cycle credit."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.common.proprio import Packet


def load(p):
    return json.loads(p.read_text())


def check_case(root, folder, model, name):
    case = root/folder/name
    base = root/folder/'branch'
    info = load(base/'source.json')
    result = load(case/'result.json')
    assert_control = load(root/folder/'control/result.json')
    if max(assert_control['replay_errors'].values())!=0.:
        raise ValueError('Different starting state')
    if not result['projected'] or result['autonomous'] or result['hand']!=digest(model):
        raise ValueError('Not a projected branch')
    donor = result['donor']
    if (name=='swaps')!=bool(donor):
        raise ValueError('Different treatment')
    if donor:
        with np.load(Path(donor)/'packets.npz') as data:
            torque, tactile = data['tau'],data['touch']
        if load(Path(donor)/'result.json')['seed']==result['seed']:
            raise ValueError('Self substitution')
    tick = info['tick']
    with np.load(base/'recent.npz') as data:
        recent = {k:data[k] for k in Packet.__annotations__}
    with np.load(Path(info['source'])/'world.npz') as data:
        opening = data['nominal'][tick-len(recent['q']):tick]
        start = data['qpos'][tick]
    with np.load(case/'packets.npz') as data, np.load(case/'world.npz') as log:
        signals = {k:data[k] for k in Packet.__annotations__}
        desired = data['desired']
        nominal = log['nominal']
        np.testing.assert_array_equal(log['qpos'][0],start)
        loads = log['tool_forces'][:,2,2]
        supported = (log['base_n']>.5)&(log['heel_n']>.1)
    net = Hand(model)
    net.samples = tick-len(opening)
    for i,base_goal in enumerate(opening[1:]):
        net.correct(base_goal,Packet(**{k:v[i] for k,v in recent.items()}))
    outputs = nominal.copy()
    for i,goal in enumerate(nominal):
        values = {k:v[i-1] for k,v in (signals if i else recent).items()}
        if donor and i:
            idx = min(i-1,len(torque)-1)
            values.update(tau=torque[idx],touch=tactile[idx])
        revised = net.correct(goal,Packet(**values))
        outputs[i,31:38] = revised[31:38]
        outputs[i,[39,42]] = revised[[39,42]]
    # A contact exception may follow the servo call but precede appending
    # the world sample. There is no saved nominal for that rejected command.
    extra = len(desired)-len(nominal)
    if extra not in (0,1) or (extra and not str(result['failure']).startswith('Unexpected contact')):
        raise ValueError('Unaccounted servo records')
    np.testing.assert_array_equal(outputs[:,31:],desired[:len(nominal),31:])
    if not np.isfinite(desired).all() or abs(np.diff(desired,axis=0)).max()>.004:
        raise ValueError('Invalid actuator targets')
    missing = int(np.sum((loads>.5)&~supported))
    if result['peak_N']!=loads.max() or result['unsupported_ms']!=missing:
        raise ValueError('Different force trace')
    return nominal,desired,dict(steps=len(nominal),rejected_unpaired=extra,
                                 unsupported_ms=missing,failure=result['failure'],
                                 peak_N=float(loads.max()),extended=result['extended'],source=donor)


def audit(root):
    torch.set_num_threads(1)
    model = root/'compress2/hand.pt'
    rows = []
    for i in range(4):
        a,ya,x = check_case(root,f'vstroke{i}',model,'project')
        b,yb,y = check_case(root,f'vstroke{i}',model,'swaps')
        n = min(len(a),len(b))
        np.testing.assert_array_equal(a[:n],b[:n])
        difference = abs(ya[:n,31:]-yb[:n,31:]).max(1)
        changed = np.flatnonzero(difference>1.e-6)
        row = dict(index=i,live=x,swapped=y,shared_nominal_ms=n,
                   first_change_ms=int(changed[0]) if len(changed) else None,
                   max_delta_mrad=float(difference.max()*1000))
        rows.append(row)
        print(i,round(x['peak_N'],2),round(y['peak_N'],2),row['first_change_ms'],flush=True)
    return dict(local_only=True,hand=digest(model),cases=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    path = args.root/'pressure_ablation.json'
    result = audit(args.root)
    if args.check:
        if result!=load(path):
            raise ValueError('Different intervention record')
    else:
        save(path,result)
