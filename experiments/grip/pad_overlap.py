"""Loaded right-pad overlap audit on short physical comparison branches.

Use the same signed visual-vertex samples as check_shell (both directions
for the palm). A support-plane bound removes only points strictly outside
the target mesh's convex envelope. Confirm the worst on the uncropped mesh.
This is not a continuous penetration depth or a whole-scene audit.
"""
import argparse
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.press_cell import Station
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load
from experiments.tamping.ungrip_geometry import Geometry,loaded_links
from experiments.tamping.ungrip_search import START,LONG_END

DIRECTIONS = np.array([s for s in product((-1.,0.,1.),repeat=3) if any(s)],dtype=float)


def interior(points,mesh):
    bound = (mesh @ DIRECTIONS.T).max(0)+1e-10
    keep = np.flatnonzero(((points>=mesh.min(0)-1e-10)&(points<=mesh.max(0)+1e-10)).all(1))
    for i in range(0,len(bound),8):
        keep = keep[(points[keep] @ DIRECTIONS[i:i+8].T<=bound[i:i+8]).all(1)]
    return keep


def depth(points,vertices,faces):
    import igl
    signed = igl.signed_distance(points,vertices,faces,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
    if not np.isfinite(signed).all():
        raise ValueError('Nonfinite mesh distances')
    return np.maximum(-1000.*signed,0.)


def measure(source,target,transforms):
    points = source[0]
    vertices,faces = target
    result = np.zeros(len(transforms))
    for i in range(0,len(transforms),16):
        group = transforms[i:i+16]
        local = np.vstack([points @ r.T+p for r,p in group])
        sel = interior(local,vertices)
        if len(sel):
            np.maximum.at(result,i+sel//len(points),depth(local[sel],vertices,faces))
    for idx in {0,int(np.argmax(result)),len(transforms)-1}:
        r,p = transforms[idx]
        full = depth(points @ r.T+p,vertices,faces).max()
        if abs(full-result[idx])>1.e-7:
            raise ValueError('Cropped and full signed tests disagree')
    return result


def relative(d,src,dst):
    inv = d.geom_xmat[dst].reshape(3,3).T
    return inv @ d.geom_xmat[src].reshape(3,3),inv @ (d.geom_xpos[src]-d.geom_xpos[dst])


def audit(g,trace,*,start=START,end=LONG_END):
    q = trace['qpos']
    loads = np.column_stack([trace['right_n'],trace['palm_n']])
    if len(q)!=end-start or len(loads)!=len(q):
        raise ValueError('Truncated branch')
    poses = {}
    for t,state in enumerate(q):
        g.d.qpos[:] = state
        mj.mj_fwdPosition(g.m,g.d)
        links = [set() for _ in range(4)]
        for c in g.d.contact:
            for a,b in (c.geom,c.geom[::-1]):
                if a in g.knob:
                    body = int(g.m.geom_bodyid[b])
                    links[g.digits[body]].add(body)
        for body,mixed in loaded_links(loads[t],links):
            poses.setdefault(body,[]).append((t,mixed,relative(g.d,g.visible[body],g.wood)))
    if not poses:
        raise ValueError('No loaded geometry')
    wood = mesh_arrays(g.m,g.wood)
    results = {}
    for body,rows in poses.items():
        label = g.m.body(body).name
        times,mixed,poses_relative = zip(*rows,strict=True)
        shell = mesh_arrays(g.m,g.visible[body])
        overlap = measure(shell,wood,poses_relative)
        if label=='right_hand_mount':
            reverse = [(r.T,-r.T @ p) for r,p in poses_relative]
            overlap = np.maximum(overlap,measure(wood,shell,reverse))
        over = overlap>PROTOCOL['max_loaded_overlap_mm']
        results[label] = dict(possible_samples=len(times),ambiguous=sum(mixed),
                              peak_mm=float(overlap.max()),at=start+int(times[overlap.argmax()]),
                              possible_violations=int(over.sum()),definite_violations=int((over&~np.array(mixed)).sum()))
    return results


def verify(folder,probes):
    info = load(folder/'source.json')
    source = Path(info['folder'])
    domain = Station.from_record(load(source/'initial.json')['domain'])
    if (info['autonomous'] or domain.seed>=10**9 or info['start']!=START or info['end']!=LONG_END
            or digest(source/'world.npz')!=info['world']):
        raise ValueError('Need a complete development release interval')
    model,_ = domain.build()
    geom = Geometry(model)
    trials = load(folder/'results.json')
    rows = {}
    for key in probes:
        path = folder/(key+'.npz')
        row = dict(failure=trials[key]['failure'],trace=digest(path))
        if not row['failure']:
            with np.load(path) as trace:
                row['links'] = audit(geom,trace)
            print(folder.name,key,[(k,round(v['peak_mm'],5),v['possible_violations'])
                                   for k,v in row['links'].items()],flush=True)
        rows[key] = row
    return dict(seed=domain.seed,source=digest(folder/'source.json'),records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('probes',nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.folder,args.probes)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different overlap audit')
    else:
        save(args.dest,result)
