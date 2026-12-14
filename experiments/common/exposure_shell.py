"""Supplementary mesh audit at every stored surface exposure, not a simulator change.

Keep this report outside the immutable episode folder. No sparse list chosen
from successful frames. A gap violation remains a rejection even if another
screen or the physical replay passed.
"""
import argparse
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.check_shell import measure
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


def summarize(shell,steps):
    if shell['samples']!=list(range(0,steps,100)):
        raise ValueError('Missing exposure frames')
    result = {}
    for side in ('left','right'):
        rows = [r for r in shell['contacts'] if r['side']==side and r['normal_N']>.5]
        if not rows or any(r['ms'] not in shell['samples'] for r in rows):
            raise ValueError('Missing loaded contacts or timing mismatch')
        violations = [r for r in rows if not (0.<=r['gap_mm']<=PROTOCOL['max_loaded_gap_mm'] and
                                              0.<=r['inside_mm']<=PROTOCOL['max_loaded_overlap_mm'])]
        result[side] = dict(count=len(rows),max_gap=max(rows,key=lambda r:r['gap_mm']),
                            max_overlap=max(rows,key=lambda r:r['inside_mm']),violations=violations)
    return result


def audit(folder):
    meta = load(folder/'initial.json')
    result = load(folder/'result.json')
    if ('intervention' in meta or meta['domain']['seed']>=10**9 or not result['success'] or result['spill']!=0.):
        raise ValueError('Need an uninterrupted ordinary spill-free development candidate')
    steps = result['samples']
    shell = measure(folder,range(0,steps,100),include_initial=True)
    summary = summarize(shell,steps)
    return dict(scope='100 ms exposures; not a continuous surface proof',world=digest(folder/'world.npz'),
                initial=digest(folder/'initial.json'),steps=steps,summary=summary,shell=shell,
                passed=all(not v['violations'] for v in summary.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.folder)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Exposure audit changed')
    else:
        save(args.dest,result)
    print(args.folder.name,result['passed'],len(result['shell']['samples']))
    for side,metrics in result['summary'].items():
        print(side,metrics['count'],len(metrics['violations']),metrics['max_gap'],metrics['max_overlap'])
