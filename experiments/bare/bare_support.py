"""Verify physical bottom support and visible wood height after the bare turn."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation,check_model
from experiments.bare.bare_report import review
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.stable_review import load


def heights(m,q):
    g = m.geom('handle')
    vertices,_ = mesh_arrays(m,g.id)
    local = Rotation.from_quat(g.quat[[1,2,3,0]]).apply(vertices)+g.pos
    top = m.geom('mat').pos[2]+m.geom('mat').size[2]
    normal = Rotation.from_quat(q[:,[57,58,59,56]]).as_matrix()[:,2,:]
    # Distance to the entire top plane is a conservative lower bound on
    # separation from the finite mat when this value is positive.
    return ((normal @ local.T).min(1)+q[:,55]-top)*1000.


def verify(root,series):
    cohort = review(root,series)
    summary = root/f'{series}_review.json'
    if load(summary)!=cohort or 'landings' not in cohort['counts']:
        raise ValueError('Different or incomplete turn review')
    records = []
    for r in cohort['records']:
        folder = root/r['name']
        path = root/(folder.name+'_mesh.json')
        mesh = load(path)
        if mesh['world']!=r['world'] or mesh['seed']!=r['seed'] or mesh['palm_pad']['samples']!=r['steps']+1:
            raise ValueError('Different station check')
        row = dict(name=r['name'],world=r['world'],mesh=digest(path),confirmed=False,failure=r['failure'])
        if r['landed']:
            m,_ = BareStation.draw(r['seed']).build()
            check_model(m)
            with np.load(folder/'world.npz') as data:
                q = np.vstack((data['qpos'][-500:],data['end_qpos']))
                gap = heights(m,q)
                base = data['base_n'][-500:]
                wood = data['handle_mat_n'][-500:]
                grip = data['grip_n'][-500:]
                minimum = float(base.min())
                row.update(wood_min_mm=float(gap.min()),wood_max_mm=float(gap.max()),
                           minimum_base_N=minimum,minimum_digit_N=float(grip.min()),spill=float(data['spill']))
                if (r['violations'] or mesh['station']['intersections'] or mesh['palm_pad']['hits'] or
                        not mesh['hands'] or mesh['hands']['min_mm']<=0. or len(base)!=500 or
                        not (gap>0.).all() or not (grip>.5).all() or minimum<=.5 or wood.any()):
                    row['failure'] = 'Unconfirmed bare support or geometry'
                else:
                    row['confirmed'] = True
        records.append(row)
    return dict(scope='final 500 ms of development turn, not tamping',cohort=digest(summary),records=records,
                confirmed=sum(r['confirmed'] for r in records))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.series)
    dest = args.root/f'{args.series}_support.json'
    if args.check:
        if load(dest)!=result:
            raise ValueError('Changed support evidence')
    else:
        save(dest,result)
    print(result['confirmed'],len(result['records']))
