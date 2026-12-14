"""Bind physical validation to exact causal finger commands and visual gaps."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_feedback import AXES
from experiments.grip.pad_trial import INPUT,prime
from experiments.common.stable_review import load
from experiments.tamping.ungrip_geometry import inspect
from experiments.tamping.ungrip_search import START,LONG_END,KEYS


def verify(root,folder):
    info = load(folder/'source.json')
    src = Path(info['folder'])
    results = load(folder/'results.json')
    models = list(info['models'])
    if (info['autonomous'] or info['world']!=digest(src/'world.npz') or info['packets']!=digest(src/'packets.npz')
            or (info['start'],info['end'])!=(START,LONG_END) or list(results)!=['control',*models,'repeat']
            or results['control']!=results['repeat'] or results['control']['failure'] or not models):
        raise ValueError('Different source or controls')
    with np.load(src/'world.npz') as data,np.load(src/'packets.npz') as signals:
        nominal = data['nominal'][:LONG_END]
        packets = {k:signals[k][:START] for k in INPUT}
        local = {k:data[k][START:LONG_END] for k in (*KEYS,'desired')}
    for key in ('control','repeat'):
        with np.load(folder/(key+'.npz')) as sim:
            for k,v in local.items():
                np.testing.assert_array_equal(v,sim[k])
    geometry = inspect(folder,['control',*models])
    if info['seed']!=geometry['seed']:
        raise ValueError('Different scene')
    for name in models:
        if (info['seed'] in load(root/name/'fit.json')['seeds'] or
                digest(root/name/'pad.pt')!=info['models'][name]):
            raise ValueError('Seed reused or model changed')
        pad,last = prime(root/name/'pad.pt',nominal,packets)
        stats = results[name]
        n = stats['samples']
        if not stats['failure'] and n!=LONG_END-START:
            raise ValueError('Missing samples')
        if not n:
            continue
        expected = local['desired'][:n].copy()
        with np.load(folder/(name+'.npz')) as sim:
            sensor = {k:sim[k] for k in INPUT}
            for i,base in enumerate(nominal[START:START+n]):
                expected[i,AXES] += pad.step(base,last)
                last = SimpleNamespace(**{k:sensor[k][i] for k in INPUT})
            np.testing.assert_array_equal(expected,sim['desired'])
            delta = expected-local['desired'][:n]
            changed = np.flatnonzero(np.any(delta!=0.,axis=1))
            prefix = int(changed[0]) if len(changed) else n
            if stats['first_change_ms']!=(START+prefix if len(changed) else None):
                raise ValueError('Incorrect divergence point')
            for k in KEYS:
                np.testing.assert_array_equal(sim[k][:prefix],local[k][:prefix])
            geometry['records'][name].update(exact_goals=n,peak_mrad=(abs(delta[:,AXES]).max(0)*1000.).tolist())
    return dict(models=info['models'],source=digest(folder/'source.json'),results=results,**geometry)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    records = [verify(args.root,f) for f in args.folders]
    if len(set(r['seed'] for r in records))!=len(records) or any(r['models']!=records[0]['models'] for r in records):
        raise ValueError('Not a matched comparison')
    result = dict(autonomous=False,scope='finger release only on recorded other drives; no overlap verdict',records=records)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different local report')
    else:
        save(args.dest,result)
