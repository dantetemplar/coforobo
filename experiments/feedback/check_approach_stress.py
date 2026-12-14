"""Check both signs of every prescribed pulse and the recorded quiet control."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.feedback.approach_stress import START,WIDTH,LENGTH,FORCE,KEYS,RIGHT,assess
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load


def verify(root,stem):
    pairs = []
    seeds = set()
    hashes = {k:digest(root/folder/filename) for k,folder,filename in (
        ('hand','fine6','hand.pt'),('wrist','wrist7','wrist.pt'))}
    for i in range(4):
        path = root/f'{stem}{i}'
        parent = root/f'wstroke{i}'
        info = load(path/'plan.json')
        data = load(path/'report.json')
        seed = info['seed']
        if (seed in seeds or seed>=10**9 or seed!=load(parent/'source.json')['seed'] or data['seed']!=seed
                or not data['local_only'] or any(info[k]!=v for k,v in hashes.items())
                or (info['start'],info['width'],info['horizon'],info['force'])!=(START,WIDTH,LENGTH,FORCE)):
            raise ValueError('Different intervention or repeated scene')
        seeds.add(seed)
        rows = data['rows']
        with np.load(path/'quiet.npz') as src:
            quiet = dict(src)
        with np.load(parent/'base6/world.npz') as log,np.load(parent/'base6/packets.npz') as packets:
            for k in (*KEYS,'nominal'):
                np.testing.assert_array_equal(quiet[k],log[k][:LENGTH])
            for k in ('desired','touch'):
                np.testing.assert_array_equal(quiet[k],packets[k][:LENGTH])
        if assess(quiet,quiet,0,False,None)!=rows['quiet']:
            raise ValueError('Different quiet replay')
        for name,sign in [('minus',-1),('plus',1)]:
            cases = []
            for frozen in (False,True):
                key = name+('_fixed' if frozen else '')
                with np.load(path/(key+'.npz')) as file:
                    w = dict(file)
                report = assess(w,quiet,sign,frozen,rows[key]['failure'])
                if report!=rows[key]:
                    raise ValueError('Physical diagnostic changed')
                cases.append(w)
            n = min(len(w['qpos']) for w in cases)
            a,b = cases
            changed = np.flatnonzero(np.any(a['desired'][:n,RIGHT]!=b['desired'][:n,RIGHT],axis=1))
            same = int(changed[0]) if len(changed) else n
            if same<=START:
                raise ValueError('Noncausal correction')
            for k in (*KEYS,'touch','desired'):
                np.testing.assert_array_equal(a[k][:same],b[k][:same])
            np.testing.assert_array_equal(a['force_y'][:n],b['force_y'][:n])
            if np.count_nonzero(a['force_y'][:n])!=WIDTH:
                raise ValueError('Incomplete pulse')
            live,fixed = rows[name],rows[name+'_fixed']
            pairs.append(dict(seed=seed,force_y_N=sign*FORCE,identical_ms=same,
                              live=live,fixed=fixed,baseline_final_mm=rows['quiet']['final_offset_mm']))
            print(seed,sign,live['residual_500_ms_mm'],fixed['residual_500_ms_mm'],live['change_ms'])
    result = dict(scope='1250 ms diagnostic with common nominal; not full cycles',pairs=pairs)
    if all(r[k]['samples']==LENGTH and not r[k]['failure'] for r in pairs for k in ('live','fixed')):
        for metric in ('residual_500_ms_mm','final_offset_mm','peak_displacement_mm'):
            a,b = [np.array([r[k][metric] for r in pairs]) for k in ('live','fixed')]
            result[metric] = dict(live_median=float(np.median(a)),fixed_median=float(np.median(b)),
                                  smaller_live=int((a<b).sum()),count=len(a))
            print(metric,result[metric])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('stem')
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.stem)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different aggregate')
    else:
        save(args.dest,result)
