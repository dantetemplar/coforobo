"""Bind the two offline prehension tests to the same fixed sensor histories."""
import argparse
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.height_effect import aggregate,contrasts
from experiments.common.stable_review import load

SOURCES = ('balance0_0','balance0_1','balance0_2','balance0_3','withdrawal0_0','council0_2')


def compare(root):
    groups = (('heldpalm','palmnet1'),('hardpalm','palmnet2'))
    seen = set()
    results = []
    changes = {name:[] for name in ('control','palmnet1','palmnet2')}
    for i,source in enumerate(SOURCES):
        pair = {}
        for prefix,name in groups:
            folder = root/f'{prefix}{i}'
            info = load(folder/'source.json')
            path = root/f'{prefix}check{i}.json'
            checked = load(path)
            if (info['source']!=str(root/source) or info['palm']!=digest(root/name/'palm.pt') or
                    checked['source']!=digest(folder/'source.json') or info['seed']!=checked['seed'] or
                    checked['outcome']!=load(folder/'results.json') or info['autonomous']):
                raise ValueError('Different source or predictor')
            record = checked['outcome']
            if record['rejected']:
                raise ValueError('No common prehistory; report the rejection separately')
            if not pair:
                if info['seed'] in seen:
                    raise ValueError('Repeated scene')
                seen.add(info['seed'])
                pair = dict(seed=info['seed'],source=source,world=info['world'],control=record['control'])
                changes['control'].append(contrasts(record['control'],record['control']))
            if pair['world']!=info['world'] or pair['control']!=record['control']:
                raise ValueError('Different baseline')
            for k in ('control','live'):
                if digest(folder/(k+'.npz'))!=checked['traces'][k]['hash']:
                    raise ValueError('Different trace')
            live = checked['traces']['live']
            summary = contrasts(pair['control'],record['live'])
            changes[name].append(summary)
            geometry = live.get('geometry',{})
            pair[name] = dict(check=digest(path),commands=live.get('exact_commands'),
                              possible_gaps=geometry.get('possible_gaps'),
                              possible_overlap=geometry.get('possible_overlap'),change=summary)
        results.append(pair)
    totals = {k:aggregate(rows) for k,rows in changes.items()}
    for k,stats in totals.items():
        print(k,stats,flush=True)
    return dict(scope='matched 6.1s local diagnostics; geometry of loaded right digits for first 2.6s',
                autonomous=False,records=results,totals=totals)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = compare(args.root)
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Changed palm comparison')
    else:
        save(args.dest,report)
