"""Bind physical prefix metrics to every planned attempt and both replay receipts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation,VERSION
from experiments.common.cell_teacher import save
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


def inspect(root,series,i,seed,hashes,turn=False):
    name = series+str(i)
    folder = root/name
    cfg = BareStation.draw(seed)
    meta = load(folder/'initial.json')
    result = load(folder/'result.json')
    actor,physics = [load(root/f'{name}_{kind}.json') for kind in ('actor','physics')]
    world = digest(folder/'world.npz')
    if (meta['weights']!=hashes or meta['domain']!=json.loads(json.dumps(asdict(cfg))) or
            meta['scope']!=('heel-free-turn' if turn else 'heel-free-prefix') or result['eligible'] or result['physical'] or
            result['seed']!=seed or result['tool']!=VERSION or result['queries']>(363 if turn else 282) or
            actor['observations']!=digest(folder/'observations.npz') or actor['weights']!=hashes or
            physics['packets']!=digest(folder/'packets.npz') or physics['period_ms']!=100):
        raise ValueError(f'Unexpected model, reset, scope or inputs in {name}')
    n = result['samples']
    for check,kind in ((actor,'actor'),(physics,'physics')):
        if (check['name']!=name or check['mode']!=kind or check['seed']!=seed or check['world']!=world or
                any(check[k]!=result[k] for k in ('level_lift','through_return'))):
            raise ValueError(f'Receipt mismatch {name}')
    if (physics['exact_steps']!=n or actor['queries']!=result['queries'] or
            actor['exact_commands']+cfg.rgb_lag_ms!=n+int(physics.get('refused_step',False))):
        raise ValueError('Incomplete replay')
    with np.load(folder/'world.npz') as data:
        q,grip,fork,pads,dose = [data[k] for k in ('qpos','grip_n','fork_n','fork_pads_n','dose')]
    if len(q)!=n or result['dose']!=dose[-1] or result['peak_fork_N']!=float(fork.max()):
        raise ValueError('Inconsistent physical trace')
    # Every loaded distal link at every saved exposure and at termination.
    links = ('left_hand_thumb_2_link','left_hand_middle_1_link','left_hand_index_1_link')
    required = [(t,link,float(grip[t,j])) for t in sorted(set(range(0,n,100))|{n-1})
                for j,link in enumerate(links) if grip[t,j]>.5]
    rows = physics['contacts']
    if [(r['ms'],r['link'],r['normal_N']) for r in rows]!=required:
        raise ValueError('Incomplete sampled contact evidence')
    bad = [r for r in rows if not (0.<=r['gap_mm']<=PROTOCOL['max_loaded_gap_mm'] and
                                    0.<=r['inside_mm']<=PROTOCOL['max_loaded_overlap_mm'])]
    if bad!=physics['violations']:
        raise ValueError('Different mesh verdict')
    tilt = np.degrees(np.arccos(np.clip(1.-2.*np.square(q[:,57:59]).sum(1),-1.,1.)))
    height = q[:,55]-q[0,55]
    high = height>.110
    dosing = (dose>0.) & (dose<1.)
    first_full = np.flatnonzero(dose==1.)
    if len(first_full):
        dosing[first_full[0]] = True
    extra = {}
    if turn:
        if actor['landed']!=result['landed'] or physics['landed']!=result['landed']:
            raise ValueError('Different landing verdict')
        extra['landed'] = result['landed']
    return dict(name=name,seed=seed,world=world,steps=n,failure=result['failure'],**extra,
                level_lift=result['level_lift'],through_return=result['through_return'],
                max_lift_mm=float(height.max()*1000),peak_tilt_above_110=float(tilt[high].max()) if high.any() else None,
                grip_gaps_ms=result['grip_gaps_ms'],fork_peak_N=float(fork.max()),fork_ms=int((fork>.25).sum()),
                dual_pad_ms=int((pads.min(1)>.05).sum()),dose_ms=int(dosing.sum()),
                dual_dose_ms=int((dosing & (pads.min(1)>.05)).sum()),button_mm=result['button_mm'],
                sampled=len(rows),violations=len(bad),max_gap_mm=max((r['gap_mm'] for r in rows),default=None),
                max_inside_mm=max((r['inside_mm'] for r in rows),default=None))


def review(root,series):
    path = root/f'{series}_plan.json'
    plan = load(path)
    seeds = plan['seeds']
    if (not plan['no_retries'] or plan['tool']!=VERSION or len(seeds)!=len(set(seeds)) or
            not seeds or not all(0<=s<10**9 for s in seeds)):
        raise ValueError('Invalid development plan')
    hashes = dict(actor=digest(root/plan['actor']/'actor.pt'),visual=digest(root/plan['visual']/'visual.npz'))
    turn = bool(plan.get('turn',False))
    records = [inspect(root,series,i,seed,hashes,turn) for i,seed in enumerate(seeds)]
    verified = [r for r in records if r['sampled'] and not r['violations']]
    extra = dict(landings=sum(r['landed'] for r in verified)) if turn else {}
    return dict(scope='development prefixes only, no full-cycle credit',plan=digest(path),weights=hashes,
                records=records,counts=dict(attempts=len(records),lifts=sum(r['level_lift'] for r in verified),
                                           fork=sum(r['fork_ms']>0 for r in verified),
                                           dose=sum(r['dose_ms']==3500 for r in verified),
                                           returns=sum(r['through_return'] for r in verified),**extra))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = review(args.root,args.series)
    output = args.root/f'{args.series}_review.json'
    if args.check:
        if result!=load(output):
            raise ValueError('Changed prefix cohort')
    else:
        save(output,result)
    print(result['counts'])
