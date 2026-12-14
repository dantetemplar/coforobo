"""Recompute the fixed development comparison and its separate stress diagnostics."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import av
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_support import heights
from experiments.bare.bare_turn import evaluate
from experiments.common.cell_teacher import save
from experiments.bare.run_bare_ppo import policies
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


def inspect(root,tag,i,seed,hashes):
    name = tag+str(i)
    folder = root/name
    info = load(folder/'initial.json')
    result = load(folder/'result.json')
    cfg = BareStation.draw(seed)
    actor,physics,mesh = [load(root/(name+'_'+k+'.json')) for k in ('actor','physics','mesh')]
    world = digest(folder/'world.npz')
    if (info['weights']!=hashes or info['domain']!=json.loads(json.dumps(asdict(cfg))) or
            'intervention' in info or cfg.pulse or result['eligible'] or result['physical'] or
            any(v['seed']!=seed or v['world']!=world for v in (actor,physics,mesh)) or
            any(v['result']!=digest(folder/'result.json') or v['name']!=name for v in (actor,physics)) or
            actor['observations']!=digest(folder/'observations.npz') or actor['weights']!=hashes or
            physics['packets']!=digest(folder/'packets.npz')):
        raise ValueError('Different models, artifacts or scene')
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    n = len(w['qpos'])
    verdict = evaluate(w,cfg,result['failure'],result['return_tick'])
    if (any(v!=result[k] for k,v in verdict.items()) or physics['exact_steps']!=n or
            actor['exact_commands']!=n-cfg.rgb_lag_ms or actor['queries']!=result['queries'] or
            (tag!='bc' and (actor['decisions']!=result['decisions'] or
                            actor['decision_hash']!=digest(folder/'decisions.npz')))):
        raise ValueError('Different score or incomplete replay')
    if result['landed'] and n!=36300+cfg.rgb_lag_ms:
        raise ValueError('Truncated landing')
    links = ('left_hand_thumb_2_link','left_hand_middle_1_link','left_hand_index_1_link')
    required = [(t,link,float(w['grip_n'][t,j])) for t in sorted(set(range(0,n,100))|{n-1})
                for j,link in enumerate(links) if w['grip_n'][t,j]>.5]
    contacts = physics['contacts']
    if required!=[(r['ms'],r['link'],r['normal_N']) for r in contacts]:
        raise ValueError('Incomplete loaded-contact inspection')
    bad = [r for r in contacts if not (0.<=r['gap_mm']<=PROTOCOL['max_loaded_gap_mm'] and
                                       0.<=r['inside_mm']<=PROTOCOL['max_loaded_overlap_mm'])]
    if physics['violations']!=bad or mesh['palm_pad']['samples']!=n+1:
        raise ValueError('Different or missing mesh evidence')
    scene = mesh['station']
    if scene['stride_ms']!=100 or scene['samples']!=len(range(0,n+1,100)):
        raise ValueError('Different station check')
    clean = bool(not bad and contacts and not scene['intersections'] and not mesh['palm_pad']['hits'] and
                 mesh['hands'] and mesh['hands']['period_ms']<=50 and mesh['hands']['min_mm']>0.)
    gap = None
    if result['landed']:
        model,_ = cfg.build()
        gap = float(heights(model,np.vstack((w['qpos'][-500:],w['end_qpos']))).min())
        clean &= gap>0.
    start = result['lift_ms']
    dose = np.flatnonzero(w['dose']>0.)[:3500]
    return dict(name=name,seed=seed,world=world,steps=n,failure=result['failure'],
                checked_landing=bool(clean and result['landed']),through_return=result['through_return'],
                min_digit_N=float(w['grip_n'][start:].min()) if start is not None else None,
                dose_min_digit_N=float(w['grip_n'][dose].min()) if len(dose) else None,
                peak_grip_N=float(w['grip_n'].sum(1).max()),fork_peak_N=float(w['fork_n'].max()),
                dual_ms=int((w['fork_pads_n'][dose].min(1)>.05).sum()),button_mm=float(w['travel'].max()*1000),
                tilt_deg=result['tilt_end_deg'],yaw=result.get('yaw_deg'),wood_min_mm=gap,
                bottom_min_N=result.get('bottom_min_last500_N'),contacts=len(contacts),violations=len(bad),
                max_gap_mm=max((r['gap_mm'] for r in contacts),default=None),
                max_overlap_mm=max((r['inside_mm'] for r in contacts),default=None),
                first_residual=actor.get('first_change_ms'),decisions=actor.get('decisions',0),
                residual_mrad=actor.get('peak_mrad'),
                receipts={k:digest(root/f'{name}_{k}.json') for k in ('actor','physics','mesh')})


def movie(root,tag,rows):
    path = root/f'{tag}_landing.mp4'
    data = load(path.with_suffix('.json'))
    if data['sha256']!=digest(path) or data['fps']!=25:
        raise ValueError('Changed video')
    for r,v in zip(rows,data['panels'],strict=True):
        if any(r[k]!=v[k] for k in ('name','seed','world','steps','failure')):
            raise ValueError('Different video panels')
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        pts = [float(f.pts*f.time_base) for f in clip.decode(stream)]
        if stream.average_rate!=25 or len(pts)!=data['frames']:
            raise ValueError('Different video rate or length')
        np.testing.assert_allclose(pts,np.arange(0,max(r['steps'] for r in rows),40)*.001,atol=1.e-8,rtol=0.)
    return data['sha256']


def stress(root,seeds,weights):
    plan = load(root/'stress_plan.json')
    if plan['seeds']!=seeds or plan['motor']!=weights or plan['interval']!=[60,120]:
        raise ValueError('Different stress plan')
    groups = ('bc','rl','substituted')
    counts = {str(f):dict.fromkeys(groups,0) for f in plan['forces']}
    evidence = []
    for i,seed in enumerate(seeds):
        folder = root/f'stress{i}'
        report = load(folder/'results.json')
        if (report['seed']!=seed or report['motor']!=weights or report['world']!=digest(root/f'bc{i}/world.npz')
                or [r['force_N'] for r in report['rows']]!=plan['forces']):
            raise ValueError('Missing perturbation or wrong source')
        for j,r in enumerate(report['rows']):
            paths = [folder/f'{j}_{k}.npz' for k in groups]
            evidence.extend(digest(p) for p in paths)
            traces = []
            for k,path in zip(groups,paths,strict=True):
                result = r['records'][k]
                with np.load(path) as data:
                    w = dict(data)
                traces.append(w)
                n = len(w['ctrl'])
                held = bool(n==300 and not result['failure'] and (w['grip_n']>.5).all() and (w['fork_n'][-50:]>.25).all())
                if held!=result['held'] or n!=result['samples'] or w['grip_n'].min()!=result['min_digit_N']:
                    raise ValueError('Different physical intervention outcome')
                counts[str(r['force_N'])][k] += int(held)
            live,quiet = traces[1:]
            for k in live:
                end = 300 if j==0 else 61
                np.testing.assert_array_equal(live[k][:end],quiet[k][:end])
            n = min(len(w['ctrl']) for w in traces[1:])
            delta = abs(live['desired'][:n]-quiet['desired'][:n]).max(1)
            ids = np.flatnonzero(delta>1.e-9)
            if (int(ids[0]) if len(ids) else None)!=r['records']['substituted']['first_change_ms']:
                raise ValueError('Different sensor intervention timing')
    return dict(counts=counts,files=evidence,plan=digest(root/'stress_plan.json'))


def compare(root,base,experiment):
    plan,_,_,motor = policies(root,base,experiment)
    proof = load(root/'update_proof.json')
    if proof['plan']!=digest(root/'plan.json') or proof['records'][-1]['actor']!=digest(motor):
        raise ValueError('Unverified policy')
    data = dict(scope='development through held landing only, not a full cycle',plan=proof['plan'],
                updates=proof['exact_updates'],decisions=proof['decisions'],solver_steps=proof['steps'])
    for tag in plan['conditions']:
        weights = dict(actor=plan['actor'],visual=plan['visual'])
        if tag!='bc':
            weights['residual'] = digest(motor)
        rows = [inspect(root,tag,i,s,weights) for i,s in enumerate(plan['held'])]
        total = sum(r['checked_landing'] for r in rows)
        data[tag] = dict(rows=rows,weights=weights,landed=total,movie=movie(root,tag,rows))
        print(tag,total,len(rows),flush=True)
    data['stress'] = stress(root,plan['held'],digest(motor))
    print(data['stress']['counts'],flush=True)
    return data


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','experiment','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = compare(args.root,args.base,args.experiment)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different comparison')
    else:
        save(args.dest,result)
