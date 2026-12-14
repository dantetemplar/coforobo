"""Offline timing of loaded heel/bottom contact and loss of left digit load.

One row per fixed ordinary development record, keeping repeated seeds explicit.
No clock, height, contact state, or force is provided to any controller.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.press_cell import Station
from experiments.common.stable_review import load

START = 34200
STOP = 36000
GROUPS = ('seat1','withdrawal0','withdrawal1','splay0','splay1','slope0','slope1',
          'outward0','outward1','balance0','council0','council1','tracking0','tracking1',
          'trustpair0','trustpair1')


def first(ms,flag):
    idx = np.flatnonzero(flag)
    return int(ms[idx[0]]) if len(idx) else None


def geometry(model):
    heel,base,mat = [model.geom(k) for k in ('heel','basket_base','mat')]
    if (heel.type.item()!=mj.mjtGeom.mjGEOM_MESH or base.type.item()!=mj.mjtGeom.mjGEOM_CYLINDER
            or mat.type.item()!=mj.mjtGeom.mjGEOM_BOX or mat.bodyid.item()!=0
            or not np.array_equal(mat.quat,[1.,0.,0.,0.]) or not np.array_equal(base.quat,[1.,0.,0.,0.])):
        raise ValueError('Different collision profiles')
    vert,_ = mesh_arrays(model,heel.id)
    points = Rotation.from_quat(heel.quat[[1,2,3,0]]).apply(vert)+heel.pos
    return points,base.pos.copy(),base.size[:2].copy(),float(mat.pos[2]+mat.size[2])


def gaps(states,profile):
    points,center,(r,h),top = profile
    normal = Rotation.from_quat(states[:,[57,58,59,56]]).as_matrix()[:,2,:]
    z = states[:,55]-top
    heel = z+(normal @ points.T).min(1)
    base = z+normal @ center-r*np.linalg.norm(normal[:,:2],axis=1)-h*abs(normal[:,2])
    return np.column_stack([heel,base])*1000.


def inspect(folder,profile,wrist):
    meta = load(folder/'initial.json')
    seed = meta['domain']['seed']
    if (seed>=10**9 or meta['domain']['pulse'] or 'intervention' in meta
            or meta['scope']!='full-development' or meta['wrist']!=wrist):
        raise ValueError(f'Unsupported landing: {folder}')
    with np.load(folder/'world.npz') as data:
        idx = slice(START,STOP)
        q = data['qpos'][idx]
        heel,base,index = data['heel_n'][idx],data['base_n'][idx],data['grip_n'][idx,2]
        correction = data['desired'][idx,17:24]-data['nominal'][idx,17:24]
    ms = np.arange(len(q))+START
    h = first(ms,heel>.1)
    b = first(ms,base>.5)
    both = first(ms,(base>.5)&(heel>.1))
    loss = first(ms,index<=.5)
    if not len(q) or not np.isfinite(q).all():
        raise ValueError('Missing landing trace')
    row = dict(name=folder.name,seed=seed,heel=h,base=b,both=both,lost_index=loss,
               last_ms=int(ms[-1]),failure=load(folder/'prefix.json')['failure'],
               max_correction_mrad=float(1000*abs(correction).max()),world=digest(folder/'world.npz'))
    if h is not None:
        i = h-START
        if i<100:
            raise ValueError('Missing approach')
        # Projection onto the plane of the mat, not an actual new collision query.
        indices = np.array([i-100,i-50,i,len(q)-1])
        height = gaps(q[indices],profile)
        speed = (height[2]-height[0])*10.
        row.update(gaps_at_heel_mm=height[2].tolist(),gaps_50_before_mm=height[1].tolist(),
                   closing_mm_s=(-speed).tolist(),last_gaps_mm=height[-1].tolist(),
                   first_heel_peak_N=float(heel[i:i+100].max()),index_before_N=float(index[i-50:i].mean()),
                   min_index_100_N=float(index[i:i+100].min()),post_heel_ms=min(100,len(q)-i))
    return row


def audit(root):
    profile = geometry(Station.from_record(load(root/'trustpair0_0/initial.json')['domain']).build()[0])
    wrist = digest(root/'wrist7/wrist.pt')
    rows = [inspect(root/f'{group}_{i}',profile,wrist) for group in GROUPS for i in range(4)]
    for row in rows:
        if row.get('lost_index') is not None or not row['both']:
            print(row['name'],row['heel'],row['base'],row['lost_index'],row.get('gaps_at_heel_mm'),flush=True)
    print(len(rows),'records',len(set(r['seed'] for r in rows)),'distinct scenes')
    return dict(scope='descriptive only, same nominal geometry, not independent episodes',wrist=wrist,records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different landing review')
    else:
        save(args.dest,result)
