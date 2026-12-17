"""Opt-in collision A/B on archived poses. Never modifies the production station."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import mujoco as mj
import numpy as np
import torch
from coforobo_h2 import drives
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.expert.v5 import verify_runtime
from coforobo.physics import Worlds, check_capacity
from coforobo.scene.tools.portafilter import ALONG

BODY = ('pelvis','torso_link','head_yaw_link',*(f'{s}_shoulder_{a}_link'
        for s in ('left','right') for a in ('pitch','roll')))


def vertices(m,i):
    mesh = int(m.geom_dataid[i])
    start = m.mesh_vertadr[mesh]
    local = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
    return Rotation.from_quat(np.roll(m.geom_quat[i],-1)).apply(local)+m.geom_pos[i]


def inset(points):
    """Largest sampled capsule on a PCA axis inside a convex body collider."""
    hull = ConvexHull(points)
    center = points[hull.vertices].mean(0)
    axis = np.linalg.eigh(np.cov(points.T))[1][:,-1]
    t = (points-center)@axis
    line = center+np.linspace(t.min(),t.max(),65)[:,None]*axis
    r = -(line@hull.equations[:,:3].T+hull.equations[:,3]).max(1)
    i,j = np.triu_indices(len(line))
    radius = np.minimum(r[i],r[j]).clip(min=0)
    k = (radius**2*(np.linalg.norm(line[i]-line[j],axis=1)+4*radius/3)).argmax()
    return line[i[k]],line[j[k]],radius[k]


def replace_geom(g,a,b,r):
    if r<=0 or not np.isfinite(np.r_[a,b,r]).all():
        raise ValueError('Invalid proxy')
    g.meshname = ''
    g.quat[:] = [1,0,0,0]
    g.size[:] = [r,0,0]
    if np.linalg.norm(a-b)<1e-6:
        g.type = mj.mjtGeom.mjGEOM_SPHERE
        g.pos[:] = a
    else:
        g.type = mj.mjtGeom.mjGEOM_CAPSULE
        g.pos[:] = 0
        g.fromto[:] = np.r_[a,b]


def tool_caps(spec):
    # Axial profile samples in mm. Keep the registration, names, friction and
    # explicit inertias; only group-3 collision shells change, not the artwork.
    for i,(a,b,r) in enumerate(((81,81,12),(83,83,10),(84,84,9),(87,87,9),
              (90,94,9.1),(97,98,9.7),(102,103,10.4),(108,108,11.1),(112,112,11.6),
              (116,116,12.4),(121,121,14.2),(126,152,15.1),(159,159,13.3),(167,181,9.9))):
        def center(u):
            return (ALONG*u+[0,0,8])*.001
        replace_geom(spec.geom(f'sleeve_{i}'),center(a),center(b),r*.001)
    for i,(z,r) in enumerate(((28,11.5),(30,11.4),(32,11.3),(36,11.2),(41,12),(46,13),
                              (55,16.5),(64.7,21.3))):
        p = np.array([0,0,z])*.001
        replace_geom(spec.geom(f'wood_{i}'),p,p,r*.001)
    for body in spec.bodies:
        shapes = [g for g in body.geoms if g.name.startswith(('shell_','palm_band_')) or g.name=='finger_pad']
        if not shapes:
            continue
        points = np.vstack([np.asarray(spec.mesh(g.meshname).uservert).reshape(-1,3)+g.pos for g in shapes])
        hull = ConvexHull(points)
        axis = 1 if 'thumb' in body.name else 0
        z = 2
        lo,hi = points.min(0),points.max(0)
        mid = (lo+hi)/2
        cross = 1-axis
        radius = .5*(hi[cross]-lo[cross])
        start,end = lo[axis]+radius,hi[axis]-radius
        if axis==1 and body.name.startswith('left'):
            start,end = end,start
        # Inscribe each cross section in the digit/palm envelope. Preserve the
        # distal pad's name; the physical contact audit still owns button checks.
        for g,u in zip(shapes,np.linspace(start,end,len(shapes)),strict=True):
            p = mid.copy()
            p[axis] = u
            n,d = hull.equations[:,:3],hull.equations[:,3]
            r = float(-(n@p+d).max())
            if r<=0:
                raise ValueError(f'No interior section for {g.name}')
            reach = np.linspace(0,(hi[z]-lo[z])/2,30)
            line = p+reach[:,None]*np.eye(3)[z]
            clearance = -(np.abs(n[:,z])*reach[:,None]+n@p+d).max(1)
            k = (clearance.clip(min=0)**2*(2*reach+4*clearance.clip(min=0)/3)).argmax()
            replace_geom(g,2*p-line[k],line[k],clearance[k])


def variant(station,reference,mode):
    if mode not in ('body','tools','both'):
        raise ValueError(mode)

    class ProxyStation(BareStation):
        def configure(self,spec):
            super().configure(spec)
            if mode in ('body','both'):
                for name in BODY:
                    g, = [g for g in spec.body(name).geoms if g.contype and g.group==3]
                    i, = np.flatnonzero((reference.geom_bodyid==reference.body(name).id)&
                                        (reference.geom_contype!=0)&(reference.geom_group==3))
                    if reference.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH:
                        raise ValueError(name)
                    # Some links (notably pelvis) infer inertia from collision
                    # meshes. Freeze the compiled inertial frame before refitting.
                    body = spec.body(name)
                    src = reference.body(name)
                    body.explicitinertial = True
                    body.mass = src.mass.item()
                    body.ipos[:] = src.ipos
                    body.iquat[:] = src.iquat
                    body.inertia[:] = src.inertia
                    replace_geom(g,*inset(vertices(reference,i)))
            if mode in ('tools','both'):
                tool_caps(spec)
    alt = ProxyStation(**vars(station))
    model,bed = alt.build()
    drives.apply(model)
    bed.apply(model,0.)
    for attr in ('body_mass','body_inertia','body_ipos','body_iquat','qpos0','geom_bodyid','geom_contype',
                 'geom_conaffinity','geom_friction','geom_solimp','geom_solref','geom_condim','geom_margin','geom_gap'):
        np.testing.assert_array_equal(getattr(model,attr),getattr(reference,attr),err_msg=attr)
    changed = model.geom_type!=reference.geom_type
    if not changed.any() or (model.geom_group[changed]!=3).any():
        raise ValueError('Unexpected collider replacement')
    return model


def label(model,i):
    g = model.geom(i)
    body = model.body(int(g.bodyid[0])).name
    for prefix,value in [('sleeve_','handle'),('wood_','wood'),('palm_band_','palm')]:
        if g.name.startswith(prefix):
            return value
    if 'hand_' in body:
        return body.split('_hand_')[0]+'_'+body.split('_hand_')[1].split('_')[0]
    return g.name or body


def sample(model,poses,worlds,repeats):
    import warp as wp
    from mujoco_warp._src import collision_driver as cd
    w = Worlds(model,worlds,'cuda:0')
    sim = w.sim
    m,d = sim.wp_model,sim.wp_data
    # No integration: qpos from each recording, collision and forward dynamics
    # at zero velocity. Never apply the resulting forces to future samples.
    sim.step_graph = None
    ctx = cd.prepare_collision_context(m,d)
    with wp.ScopedCapture() as capture:
        d.nacon.zero_()
        cd._narrowphase(m,d,ctx)
    names = [label(model,i) for i in range(model.ngeom)]
    def timing(fn):
        values = []
        fn()
        for _ in range(3):
            a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(repeats):
                fn()
            b.record()
            b.synchronize()
            values.append(a.elapsed_time(b)/repeats)
        return median(values)
    times,contacts = [],{}
    for t in range(0,len(poses),worlds):
        q = poses[t:t+worlds]
        sim.reset()
        w.qpos.copy_(w.qpos.new_tensor(q[np.arange(worlds)%len(q)]))
        sim.forward()
        check_capacity(d)
        n = int(w.nacon[0])
        c = d.contact
        idx,geom,dist,frame = [wp.to_torch(x)[:n].cpu().numpy() for x in (c.worldid,c.geom,c.dist,c.frame)]
        for j,(a,b),z,f in zip(idx,geom,dist,frame,strict=True):
            if j>=len(q) or z>=0:
                continue
            first,last = names[a],names[b]
            key = (t+int(j),*sorted((first,last)))
            if key not in contacts or contacts[key][0]>z:
                contacts[key] = (float(z),f.reshape(-1)[:3].copy()*(1 if first<=last else -1))
        full = timing(sim.forward)
        check_capacity(d)
        d.ncollision.zero_()
        cd.nxn_broadphase(m,d,ctx)
        narrow = timing(lambda:wp.capture_launch(capture.graph))
        check_capacity(d)
        times.append(dict(frame=t,forward_ms=full,narrow_ms=narrow))
    return times,contacts


def compare(ref,alt):
    groups = {}
    for key in sorted(ref.keys()|alt.keys()):
        _,a,b = key
        name = f'{a}/{b}'
        row = groups.setdefault(name,dict(ref=0,miss=0,extra=0,depth_mm=0.,angle_deg=0.))
        row['ref'] += key in ref
        row['miss'] += key not in alt
        row['extra'] += key not in ref
        if key in ref and key in alt:
            z,n = ref[key]
            y,m = alt[key]
            row['depth_mm'] = max(row['depth_mm'],1000*abs(z-y))
            row['angle_deg'] = max(row['angle_deg'],float(np.degrees(np.arccos(np.clip(n@m,-1.,1.)))))
    return groups


def main():
    import warp as wp
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path)
    p.add_argument('--worlds',type=int,default=128)
    p.add_argument('--repeats',type=int,default=15)
    p.add_argument('--modes',nargs='+',choices=['body','tools','both'],default=['body','tools','both'])
    args = p.parse_args()
    if not 1<=args.worlds<=128 or not 1<=args.repeats<=100:
        p.error('Outside diagnostic budget')
    info = json.loads((args.episode/'result.json').read_text())
    station = BareStation.from_record(info['domain'])
    reference,bed = station.build()
    drives.apply(reference)
    bed.apply(reference,0.)
    with np.load(args.episode/'render.npz') as data:
        poses = data['qpos']
    verify_runtime()
    wp.init()
    stream = torch.cuda.Stream()
    with torch.no_grad(),torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        times,contacts = sample(reference,poses,args.worlds,args.repeats)
        print(json.dumps(dict(mode='mesh',seed=info['seed'],frames=len(poses),times=times)),flush=True)
        for mode in args.modes:
            model = variant(station,reference,mode)
            times,other = sample(model,poses,args.worlds,args.repeats)
            print(json.dumps(dict(mode=mode,times=times,groups=compare(contacts,other))),flush=True)


if __name__=='__main__':
    main()
