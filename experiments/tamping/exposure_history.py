"""Reconcile previously shown developer examples with the denser hand audit.

These six selected recordings come from different policies. Never aggregate
this list as a stability score. Original evidence remains read-only.
"""
import argparse
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.review_screened import exposure_violation
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


NAMES = ('tuned1','tangent0_1','visible0_2','aligned0_2','seat1_2','outward1_3')


def history(root):
    dense = {}
    for name in ('dense1.json','dense2.json'):
        report = load(root/name)
        if report['step_ms']!=1 or report['pair']!='pf_basket_wall:tamper_steel':
            raise ValueError('Different tool pair')
        for row in report['records']:
            dense[row['name']] = row
    records = []
    for name in NAMES:
        folder = root/name
        info = load(folder/'initial.json')
        result = load(folder/'result.json')
        surface = root/(name+'_exposures.json')
        world = digest(folder/'world.npz')
        entry = dict(samples=result['samples'],hash=world)
        if (info['scope']!='full-development' or not result['success'] or 'intervention' in info
                or dense[name]['seed']!=info['domain']['seed'] or dense[name]['world']!=world
                or dense[name]['hit_count'] or dense[name]['samples']!=entry['samples']):
            raise ValueError('Not a previously screened recording')
        bad = exposure_violation(root,folder,entry)
        summary = load(surface)['summary']
        worst = max((x['max_gap'] for x in summary.values()),key=lambda x:x['gap_mm'])
        records.append(dict(name=name,seed=info['domain']['seed'],actor=info['actor'],hand=info['hand'],
                            wrist=info['wrist'],world=world,exposures=digest(surface),worst_gap=worst,
                            retain_geometry_credit=bad is None,violation=bad))
        print(name,'retain' if bad is None else 'reject',worst['link'],round(worst['gap_mm'],5))
    return dict(scope='selected historical records, mixed versions; no success rate',
                gap_limit_mm=PROTOCOL['max_loaded_gap_mm'],records=records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = history(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different exposure comparison')
    else:
        save(args.dest,result)
