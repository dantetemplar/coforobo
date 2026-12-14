"""Offline single-query image intervention in the learned Machine pathway only.

Use real stereo crops from the same trial, never a world flag as a feature.
Hold the DINO motor estimate, measured history and preceding actions fixed.
The donor crops differ in more than the lamp. Not a closed-loop wait test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.late_net import BothHands,JOINTS,context
from experiments.stable.stable_net import Machine, LAGS, KNOTS, STRIDE
from experiments.common.stable_review import load


@torch.no_grad()
def forecast(net,vision,weights,history,estimate,patch,last,increment):
    z = vision(torch.from_numpy(patch[None]))
    code = net(torch.from_numpy(history[None]),z)[0].tanh()
    chart = weights['whiten'].numpy()
    coeff = torch.addmv(weights['bias'],weights['weight'].T,code).numpy().reshape(len(chart),-1)
    factors = context(estimate[None],weights['degree']) @ chart
    knots = (factors @ coeff).reshape(KNOTS,len(JOINTS))
    angle = CubicSpline(np.arange(KNOTS)*10.,knots)(np.arange(100*STRIDE))
    shift = last+increment-angle[0]
    u = np.linspace(0.,1.,100)[:,None]
    angle[:100] += shift*(1.-u*u*(3.-2.*u))
    if not np.isfinite(angle).all():
        raise ValueError('Nonfinite counterfactual')
    return angle,float(abs(shift).max()),float(abs(np.diff(angle,axis=0,prepend=last[None])).max())


def inspect(folder,net,vision,weights,actor_hash):
    meta = load(folder/'initial.json')
    if (meta['actor']!=actor_hash or 'intervention' in meta or meta['domain']['seed']>=10**9
            or meta['domain']['pulse'] or meta['scope']!='full-development'):
        raise ValueError('Different model or not an ordinary development trace')
    with np.load(folder/'observations.npz') as obs,np.load(folder/'world.npz') as world:
        x = np.concatenate((obs['sensors'][:,-1],obs['previous'][:,JOINTS]),axis=1)
        estimates,ticks,patches = obs['estimate'],obs['ticks'],obs['rgb'][:,:,32:64,:32]
        nominal = world['nominal'][:,JOINTS]
        dose = world['dose']
    panels = (186,189,192,195)
    np.testing.assert_array_equal(ticks,np.arange(len(ticks))*100+meta['domain']['rgb_lag_ms'])
    # Audit the appearances after the fact. No dose information enters forecast.
    if not all(0.<dose[100*i-1]<1. if i<192 else dose[100*i-1]==1. for i in panels):
        raise ValueError('Unmatched lamp transition')
    arm = np.isin(JOINTS,np.arange(17,24))
    rows = []
    for i in panels:
        t = int(ticks[i])
        last = x[i,221:]
        increment = nominal[t-1]-nominal[t-2]
        ref = nominal[t:t+100*STRIDE]
        values = []
        for donor in panels:
            y,shift,slew = forecast(net,vision,weights,x[i-np.array(LAGS)],estimates[i],patches[donor],last,increment)
            refused = shift>.025 or slew>.004
            if donor==i:
                if refused:
                    raise ValueError('Refused recorded command')
                np.testing.assert_array_equal(y,ref)
            values.append(dict(exposure=100*donor,shift_rad=shift,unclipped_slew=slew,refused=refused,
                               arm_motion_mrad=None if refused else float(abs(y[:,arm]-last[arm]).max()*1000),
                               peak_change_mrad=None if refused else float(abs(y-ref).max()*1000)))
        rows.append(dict(exposure=100*i,issued_ms=t,forecasts=values))
    print(folder.name,[['refused' if r['refused'] else round(r['arm_motion_mrad'],4) for r in row['forecasts']] for row in rows],flush=True)
    return dict(name=folder.name,seed=meta['domain']['seed'],world=digest(folder/'world.npz'),
                observations=digest(folder/'observations.npz'),contrasts=rows)


def study(root):
    torch.set_num_threads(1)
    model = root/'field9/actor.pt'
    weights = torch.load(model,weights_only=True,map_location='cpu')
    vision = Machine().eval()
    vision.load_state_dict(weights['machine'])
    net = BothHands(sight=True,trunk=True).eval()
    net.load_state_dict(weights['net'])
    sha = digest(model)
    records = [inspect(root/f'refinery1_{i}',net,vision,weights,sha) for i in range(4)]
    if [r['seed'] for r in records]!=load(root/'refinery1_plan.json')['seeds']:
        raise ValueError('Different cohort')
    return dict(scope='offline crop swaps in Machine only; not a physical or lamp-only test',
                actor=sha,exact_original_forecasts=16,records=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = study(args.root)
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Different crop contrast')
    else:
        save(args.dest,report)
