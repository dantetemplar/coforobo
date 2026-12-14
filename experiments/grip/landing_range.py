"""Offline audit of saturation in wrist6 during the approach to the mat.

The nominal command, packet and issued adjustment are recorded independently.
Only the audit uses mat contacts and elapsed time. The direction-preserving
alternative here evaluates angular distortion, not a physical counterfactual.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load
from experiments.grip.radial_limit import radial
from experiments.common.support_net import Support
from experiments.grip.train_support import observed


def probe(folder,weights):
    meta = load(folder/'initial.json')
    if (meta['wrist']!=digest(weights) or meta['domain']['seed']>=10**9 or
            meta['scope']!='full-development' or meta['domain']['pulse'] or 'intervention' in meta):
        raise ValueError('Expected ordinary development on the same left controller')
    with np.load(folder/'world.npz') as data:
        start = 34200
        end = min(len(data['grip_n']),36000)
        if end<=start:
            raise ValueError('No landing history')
        grip,base,heel = [data[k][start:end] for k in ('grip_n','base_n','heel_n')]
        nominal = data['nominal'][start:end]
        offset = 1.e3*(data['desired'][start:end,17:24]-nominal[:,17:24])
    with np.load(folder/'packets.npz') as data:
        signals = observed(data)[start:end]
    model = Support(weights).net
    # The first network query is at index 1 using packet 0, not index 0.
    positions = np.arange(1,len(signals),10)
    x = np.column_stack([nominal[:,np.r_[14,17:24]],signals])[positions]
    with torch.no_grad():
        x = torch.as_tensor(x,dtype=torch.float32)
        z = ((x-model.mean)/model.scale).clamp(-5,5)
        raw = model.feedback(z)
        modulation = model.modulate(z[:,:8]).sigmoid()
        standard = model(x)[1]
        torch.testing.assert_close(standard,raw.clamp(-3,3)*modulation*7.)
        preserved = radial(raw,3.)*modulation*7.
        unbounded = raw*modulation*7.
        saturated = (raw.abs().amax(1)>3.).numpy()
    both = (base>.5)&(heel>.1)
    def first(flag,indices):
        return int(indices[np.argmax(flag)])+start if flag.any() else None
    ordinary = np.arange(len(grip))
    return dict(name=folder.name,seed=meta['domain']['seed'],end=end,
                first_supported=first(both,ordinary),first_saturated=first(saturated,positions),
                saturated_queries=int(saturated.sum()),total_queries=len(x),
                terminal_N=grip[-1].tolist(),initial_N=grip[0].tolist(),
                first_missing_digit=first((grip<=.5).any(axis=1),ordinary),
                max_applied_mrad=abs(offset).max(axis=0).tolist(),
                max_raw_request_mrad=unbounded.abs().amax(0).tolist(),
                max_direction_difference_mrad=float((standard-preserved).abs().max()),
                failure=load(folder/'prefix.json')['failure'])


def audit(root):
    weights = root/'wrist6/wrist.pt'
    torch.set_num_threads(1)
    rows = []
    for name in ('adaptiveb','detailed','tangent0_','tangent1_','visible0_','visible1_','aligned0_','aligned1_'):
        for i in range(8 if name=='adaptiveb' else 4):
            record = probe(root/f'{name}{i}',weights)
            rows.append(record)
            if record['first_saturated'] or record['first_missing_digit']:
                print(record['name'],record['first_saturated'],record['first_supported'],record['first_missing_digit'],
                      np.round(max(record['max_raw_request_mrad']),2),flush=True)
    return dict(scope='observational only; repeated seeds; no intervention',wrist=digest(weights),rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different saturation diagnostics')
    else:
        save(args.dest,result)
