"""Validate disjoint local palm-feedback trials and audit the actual pickup."""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.grip.pad_overlap import audit as overlap
from experiments.paired.palm_trial import prime,modify
from experiments.feedback.pickup_height import START,LENGTH,GRASP,KEYS,measure
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.tamping.ungrip_geometry import Geometry


def grasp_screen(geometry,trace):
    short = {k:trace[k][:GRASP] for k in ('qpos','right_n','palm_n','park_n','normal')}
    mask = trace['ids']<GRASP
    short.update(idx=trace['ids'][mask],gaps=trace['gaps'][mask])
    gaps = geometry.audit(short,START+GRASP,start=START)
    inside = overlap(geometry,short,start=START,end=START+GRASP)
    if set(inside)!=set(gaps['links']):
        raise ValueError('Different sampled links')
    for key,v in inside.items():
        if v['possible_samples']!=gaps['links'][key]['loaded']:
            raise ValueError('Different loaded samples')
    return dict(gaps=gaps['links'],overlap=inside,
                possible_gaps=sum(v['possible_violations'] for v in gaps['links'].values()),
                possible_overlap=sum(v['possible_violations'] for v in inside.values()))


def inspect(folder,wrist,palm):
    info = load(folder/'source.json')
    outcome = load(folder/'results.json')
    source = Path(info['source'])
    if (info['autonomous'] or info['seed'] in load(palm.parent/'fit.json')['seeds'] or
            info['seed']>=10**9 or info['wrist']!=digest(wrist) or info['palm']!=digest(palm) or
            info['world']!=digest(source/'world.npz') or info['signals']!=digest(source/'packets.npz')):
        raise ValueError('Wrong validation inputs')
    net,status = prime(palm,source)
    result = dict(source=digest(folder/'source.json'),seed=info['seed'],outcome=outcome)
    if outcome['rejected']:
        if net is not None or outcome['first_early_ms']!=status:
            raise ValueError('Unexpected rejection')
        return result
    if net is None or outcome['control']!=outcome['repeat']:
        raise ValueError('No matching prefix or control')
    cell,pair,previous,goals,original,tick = branch(Path(info['folder']),wrist)
    if source!=original or tick!=START or info['seed']!=cell.domain.seed or cell.support_n or cell.domain.pulse:
        raise ValueError('Wrong initial state')
    for k in Packet.__annotations__:
        np.testing.assert_array_equal(getattr(previous,k),getattr(status,k))
    with np.load(source/'world.npz') as data:
        reference = {k:data[k][START:START+LENGTH] for k in (*KEYS,'nominal','desired')}
    for key in ('control','repeat'):
        with np.load(folder/(key+'.npz')) as sim:
            for k,val in reference.items():
                np.testing.assert_array_equal(sim[k],val)
    geometry = Geometry(cell.model)
    result['traces'] = {}
    for key in ('control','live'):
        p = folder/(key+'.npz')
        with np.load(p) as data:
            trace = dict(data)
        n = len(trace['normal'])
        row = dict(hash=digest(p),steps=n)
        if not outcome[key]['failure'] and n!=LENGTH:
            raise ValueError('Incomplete run')
        np.testing.assert_array_equal(trace['nominal'],goals[:n])
        if key=='live' and n:
            requests,issued = [],[]
            for i,base in enumerate(goals[:n]):
                desired = modify(net,base,previous)
                requests.append(desired)
                issued.append(pair.correct(desired,previous))
                previous = Packet(**{k:trace[k][i] for k in Packet.__annotations__})
            np.testing.assert_array_equal(trace['refined'],requests)
            np.testing.assert_array_equal(trace['desired'],issued)
            diff = trace['refined']-goals[:n]
            changed = np.flatnonzero(np.any(diff!=0.,axis=1))
            same = int(changed[0]) if len(changed) else n
            if outcome['common_ms']!=same:
                raise ValueError('Incorrect common command count')
            for k,val in reference.items():
                np.testing.assert_array_equal(trace[k][:same],val[:same])
            row.update(peak_mrad=float(abs(diff).max()*1000),exact_commands=n)
        if n:
            ids,gap = trace['ids'],trace['gaps']
            if measure(cell.model,trace,cell.domain.rgb_lag_ms,outcome[key]['failure'])!=outcome[key]:
                raise ValueError('Different contact or pose metrics')
            np.testing.assert_array_equal(trace['ids'],ids)
            np.testing.assert_array_equal(trace['gaps'],gap)
        if n>=GRASP:
            row['geometry'] = grasp_screen(geometry,trace)
        result['traces'][key] = row
        print(folder.name,key,n,outcome[key]['failure'],outcome[key].get('early_violations'),
              row.get('geometry',{}).get('possible_gaps'),row.get('geometry',{}).get('possible_overlap'),flush=True)
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','palm','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    result = inspect(args.folder,args.wrist,args.palm)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Different palm verification')
    else:
        save(args.dest,result)
