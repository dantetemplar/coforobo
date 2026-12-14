"""Independent per-saved-step triangle check of the tight steel/basket interface.

Read only the state record and visual meshes. This is supplementary to the
broader cell clearance audit. A negative result is not continuous-time proof.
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


def placement(q,local,rotation):
    body = Rotation.from_quat(q[:,[4,5,6,3]])
    return q[:,:3]+body.apply(local),body.as_matrix() @ rotation


def bounds(p,r,vertices):
    lo,hi = vertices.min(0),vertices.max(0)
    center = p+r @ ((lo+hi)*.5)
    extent = abs(r) @ ((hi-lo)*.5)
    return center-extent,center+extent


def inspect(folder):
    meta = load(folder/'initial.json')
    if meta['domain']['seed']>=10**9 or meta['scope']!='full-development' or 'intervention' in meta:
        raise ValueError('Expected ordinary development record')
    m,_ = Station.from_record(meta['domain']).build()
    with np.load(folder/'world.npz') as data:
        q = data['qpos']
    if not np.isfinite(q).all() or len(q)!=load(folder/'prefix.json')['samples']:
        raise ValueError('Invalid physical trace')
    hits,narrow = intersections(m,q)
    groups = np.split(hits,np.flatnonzero(np.diff(hits)>1)+1) if hits else []
    if (folder/'clearance.json').exists():
        result = load(folder/'clearance.json')
        old = result['intersections'].get('pf_basket_wall:tamper_steel',[])
        if not set(old).issubset(hits):
            raise ValueError('Missing prior mesh intersection')
    row = dict(name=folder.name,seed=meta['domain']['seed'],samples=len(q),narrow_samples=narrow,
               hit_count=len(hits),inclusive_intervals=[[int(g[0]),int(g[-1])] for g in groups],
               world=digest(folder/'world.npz'))
    print(folder.name,len(q),narrow,len(hits),row['inclusive_intervals'][:5],flush=True)
    return row


def intersections(m,q):
    import fcl
    objects = []
    check = mj.MjData(m)
    for name,link,addr in [('pf_basket_wall','basket',53),('tamper_steel','tamper',60)]:
        indices = [i for i in range(m.ngeom) if m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH
                   and m.geom_dataid[i]==m.mesh(name).id and m.geom_bodyid[i]==m.body(link).id
                   and m.geom_rgba[i,3]>0.]
        geom, = indices
        vertices,faces = mesh_arrays(m,geom)
        rot = Rotation.from_quat(m.geom_quat[geom,[1,2,3,0]]).as_matrix()
        p,r = placement(q[:,addr:addr+7],m.geom_pos[geom],rot)
        # Cross-check the body and local mesh frames on nontrivial poses.
        for i in np.linspace(0,len(q)-1,23).astype(int):
            check.qpos[:] = q[i]
            mj.mj_forward(m,check)
            np.testing.assert_allclose(p[i],check.geom_xpos[geom],atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(r[i],check.geom_xmat[geom].reshape(3,3),atol=1.e-12,rtol=0.)
        mesh = fcl.BVHModel()
        mesh.beginModel(len(vertices),len(faces))
        mesh.addSubModel(vertices,faces)
        mesh.endModel()
        objects.append((mesh,p,r,*bounds(p,r,vertices)))
    (_,_,_,a,b),(_,_,_,c,d) = objects
    possible = np.flatnonzero(((a<=d+1.e-10)&(c<=b+1.e-10)).all(1))
    hits = []
    for i in possible:
        x,y = [fcl.CollisionObject(mesh,fcl.Transform(r[i],p[i])) for mesh,p,r,_,_ in objects]
        if fcl.collide(x,y,fcl.CollisionRequest(),fcl.CollisionResult()):
            hits.append(int(i))
    return hits,len(possible)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = dict(pair='pf_basket_wall:tamper_steel',step_ms=1,records=[inspect(p) for p in args.folders])
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different dense geometry report')
    else:
        save(args.dest,result)
