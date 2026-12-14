"""Visual-gap survey on the original wrist7 cohort. No success filtering.

Use a common kinematic model for the same rigid meshes; only their qpos
placements enter FCL, never an approximate load from this model. Use recorded
forces/packets. Survey scores are lower bounds and not trial acceptance.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.bare.heel_order import GROUPS
from experiments.common.press_cell import Station
from experiments.common.proximal_gap import distances,load_floor,runs
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load

START = 40000
STOP = 42600


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def pose(m,state):
    d = mj.MjData(m)
    d.qpos[:] = state
    mj.mj_kinematics(m,d)
    palm = d.body('right_hand_mount')
    tool = d.body('tamper')
    frame = palm.xmat.reshape(3,3).T
    origin = frame @ (tool.xpos-palm.xpos)*1000
    axis = frame @ tool.xmat.reshape(3,3)[:,2]
    return dict(tool_in_palm_mm=origin.tolist(),axis_in_palm=axis.tolist(),
                palm_rotvec=Rotation.from_matrix(frame.T).as_rotvec().tolist())


def inspect(m,path,record):
    meta = load(path/'initial.json')
    if (meta['domain']['seed']!=record['seed'] or record['seed']>=10**9 or
            'intervention' in meta or meta['domain']['pulse'] or digest(path/'world.npz')!=record['world']):
        raise ValueError('Different source')
    with np.load(path/'world.npz') as data:
        steps = len(data['qpos'])
        row = dict(name=path.name,world=record['world'],seed=record['seed'],steps=steps,
                   outcome=load(path/'prefix.json')['failure'])
        if steps<=START:
            return dict(row,measured=False)
        q = data['qpos'][START:STOP]
        load_n = data['right_n'][START:STOP+1]
        park = data['park_n'][START:STOP]
        palm = data['palm_n'][START:STOP]
    with np.load(path/'packets.npz') as data:
        touch = data['touch'][START:STOP+1]
    lower = load_floor(touch,load_n)
    idx = np.flatnonzero(lower>.5)
    if not len(idx):
        raise ValueError(f'No early tactile exposure in {path}')
    gap = distances(m,q,idx)
    bad = idx[gap>PROTOCOL['max_loaded_gap_mm']]
    worst = int(idx[gap.argmax()])
    first_contact = first((load_n[:len(q)].sum(1)+palm)>.5)
    if first_contact is None:
        raise ValueError('Missing grip')
    before = max(0,first_contact-50)
    index = first(load_n[:,2]>.5)
    lift = first(park<.1)
    if not np.isfinite(gap).all() or lift is None or first_contact>=lift:
        raise ValueError(f'Unexpected grasp order in {path}')
    row.update(measured=True,checked=len(idx),packets=digest(path/'packets.npz'),
               first_contact=first_contact+START,first_middle=int(idx[0])+START,lift=lift+START,
               index_delay_ms=None if index is None else index-int(idx[0]),
               violations=len(bad),before_lift=int((bad<lift).sum()),intervals=runs(bad+START),
               max_gap_mm=float(gap.max()),peak_at=worst+START,lower_N=float(lower[worst]),
               before=pose(m,q[before]),onset=pose(m,q[idx[0]]),peak=pose(m,q[worst]),
               prior_contact_ms=before+START,grasp=pose(m,q[-1]))
    print(row['name'],row['checked'],row['violations'],row['before_lift'],round(row['max_gap_mm'],5),flush=True)
    return row


def collect(root,source):
    rows = load(source)['records']
    if [r['name'] for r in rows]!=[f'{g}_{i}' for g in GROUPS for i in range(4)]:
        raise ValueError('Different fixed cohort')
    cfg = Station.from_record(load(root/rows[0]['name']/'initial.json')['domain'])
    model,_ = cfg.build()
    results = [inspect(model,root/r['name'],r) for r in rows]
    return dict(scope='loaded proximal visual gap lower bound during pickup; repeated resets',
                source=digest(source),start=START,end_exclusive=STOP,records=results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','source','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = collect(args.root,args.source)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Different pickup survey')
    else:
        save(args.dest,result)
