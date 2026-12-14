"""Per-step lower-bound check for a visible gap at the right middle knuckle.

This targets the recurrent visual defect on right_hand_middle_0_link. The
first four taxels of the middle finger belong exclusively to this phalanx;
thresholding and saturation can only *decrease* their summed load. The
recorded pressure from integration i is latched into packet i+1. A measured
sum >.5 N is sufficient for a loaded contact; a smaller sum proves nothing.
No physical state or rollout score is changed by this offline check.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.dex3 import layout
from experiments.common.press_cell import Station
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load

LINK = 'right_hand_middle_0_link'


def load_floor(touch,normal):
    if len(touch)!=len(normal) or touch.shape[1:]!=(2,33):
        raise ValueError('Different packet stream')
    lower = touch[1:,1,7:11].sum(1)
    if not np.isfinite(lower).all() or np.any(lower<0.) or np.any(lower>normal[:-1,1]+1.e-7):
        raise ValueError('Not a lower bound on middle-finger load')
    return lower


def runs(indices):
    if not len(indices):
        return []
    return [[int(g[0]),int(g[-1])] for g in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)]


def distances(model,q,indices):
    import fcl
    data = mj.MjData(model)
    link = model.body(LINK)
    finger, = [g for g in range(link.geomadr.item(),link.geomadr.item()+link.geomnum.item())
               if model.geom_group[g]==2]
    items = []
    for geom in (finger,model.geom('tamper_walnut').id):
        vertices,faces = mesh_arrays(model,geom)
        mesh = fcl.BVHModel()
        mesh.beginModel(len(vertices),len(faces))
        mesh.addSubModel(vertices,faces)
        mesh.endModel()
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation,model.geom_quat[geom])
        items.append((mesh,model.geom_bodyid[geom],rotation.reshape(3,3),model.geom_pos[geom],geom))
    request = fcl.DistanceRequest()
    gaps = []
    for t in indices:
        data.qpos[:] = q[t]
        mj.mj_kinematics(model,data)
        objects = []
        for mesh,body,rotation,position,geom in items:
            r = data.xmat[body].reshape(3,3)
            transform = r @ rotation
            origin = data.xpos[body]+r @ position
            if t%100==0:
                mj.mj_fwdPosition(model,data)
                np.testing.assert_allclose(origin,data.geom_xpos[geom],atol=1.e-12,rtol=0.)
                np.testing.assert_allclose(transform,data.geom_xmat[geom].reshape(3,3),atol=1.e-12,rtol=0.)
            objects.append(fcl.CollisionObject(mesh,fcl.Transform(transform,origin)))
        value = fcl.distance(*objects,request,fcl.DistanceResult())
        if not np.isfinite(value):
            raise ValueError('Nonfinite mesh distance')
        gaps.append(max(0.,1000.*value))
    return np.array(gaps)


def inspect(folder):
    info = load(folder/'initial.json')
    if info['domain']['seed']>=10**9 or 'intervention' in info or not load(folder/'result.json')['success']:
        raise ValueError('Expected completed development motion')
    patch, = [p for name,p in layout(1) if name==LINK]
    if patch.start!=7 or len(patch.centers)!=4 or patch.side!=1:
        raise ValueError('Different tactile layout')
    with np.load(folder/'world.npz') as data,np.load(folder/'packets.npz') as signals:
        q = data['qpos']
        normal = data['right_n']
        lower = load_floor(signals['touch'],normal)
    ids = np.flatnonzero(lower>.5)
    if not len(ids):
        raise ValueError('Missing proximal tactile stream')
    m,_ = Station.from_record(info['domain']).build()
    gap = distances(m,q,ids)
    reference = load(folder.parent/(folder.name+'_exposures.json'))
    if reference['world']!=digest(folder/'world.npz'):
        raise ValueError('Different visual exposure source')
    common = {int(i):v for i,v in zip(ids,gap,strict=True) if i%100==0}
    matches = 0
    for row in reference['shell']['contacts']:
        if row['link']==LINK and row['ms'] in common:
            np.testing.assert_allclose(row['gap_mm'],common[row['ms']],rtol=0.,atol=1.e-7)
            matches += 1
    if not matches:
        raise ValueError('No common geometry samples')
    bad = ids[gap>PROTOCOL['max_loaded_gap_mm']]
    peak = int(gap.argmax())
    row = dict(name=folder.name,world=reference['world'],packets=digest(folder/'packets.npz'),
               samples=len(q),checked=len(ids),shared_exposures=matches,violations=len(bad),
               inclusive_intervals=runs(bad),max_gap_mm=float(gap[peak]),at_ms=int(ids[peak]),
               min_normal_at_worst_N=float(lower[ids[peak]]))
    print(folder.name,len(ids),len(bad),row['max_gap_mm'],row['at_ms'],row['min_normal_at_worst_N'],flush=True)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    rows = [inspect(folder) for folder in args.folders]
    result = dict(scope='supplementary lower bound on loaded visual gaps',link=LINK,records=rows)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different proximal contact check')
    else:
        save(args.dest,result)
