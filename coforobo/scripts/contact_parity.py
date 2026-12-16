"""Freeze pre-integration finger/handle poses, then audit candidate MJWarp collisions.

Use the locked 4.1 CPU backend for --record. An alternate installation may run
--check without changing production simulation or importing mjlab's solver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.physics import check_capacity, device_name
from coforobo.scripts import mjlab_windows as windows


def _pairs(c):
    m = c.model
    handles = [i for i,name in enumerate(c.names) if name=='handle' and m.geom_contype[i]]
    return [(f,h) for f in range(m.ngeom) if m.geom_bodyid[f] in c.digits and m.geom_contype[f]
            for h in handles if m.geom_contype[f]&m.geom_conaffinity[h] or m.geom_contype[h]&m.geom_conaffinity[f]]


def record(root,case,*,caps=False):
    from coforobo.physics import SplitStep
    identity = SplitStep('mjlab').provenance()
    if (mj.__version__!='4.1.0' or identity['mujoco_warp']!='4.1.0'
            or 'collision_gjk_sha256' in identity or identity['deterministic'] or device_name()!='cpu'):
        raise ValueError('Record with the unmodified 4.1.0 runtime on CPU, normal contact ordering')
    source = windows.OUT if case==2 else windows.OUT.with_name('windows_turn3')
    root.mkdir(exist_ok=True,parents=True)
    frames = []
    domain = None
    names = []
    pairs = []
    def capture(c):
        # mj_geomDistance reads the same pre-integration geom transforms as the
        # solver, not the next qpos. No mj_forward after stepping.
        m,d = c.model,c.data
        if not pairs:
            pairs.extend(_pairs(c))
            names.extend(m.geom(i).name for i in range(m.ngeom))
        distances = [mj.mj_geomDistance(m,d,f,h,.01,None) for f,h in pairs]
        frames.append((d.geom_xpos.astype('f'),d.geom_xquat.astype('f'),distances))
    ticks = []
    for key in windows.WINDOWS:
        with np.load(source/f'{key}.npz') as data:
            snap = dict(data)
        if domain is None:
            domain = snap['domain']
        if str(domain)!=str(snap['domain']):
            raise ValueError('Cannot mix domains in a single reference')
        n = len(frames)
        _,failure,_ = windows.replay(snap,'mjlab',2. if caps else 0.,capsules=caps,middle=caps,observe=capture)
        ticks.extend(range(int(snap['tick']),int(snap['tick'])+len(frames)-n))
        print(case,key,len(frames)-n,failure,flush=True)
    if domain is None or not pairs:
        raise ValueError('Missing domain or physical contacts')
    pos,quat,distance = map(np.array,zip(*frames,strict=True))
    with (root/f'turn{case}.npz').open('xb') as f:
        np.savez_compressed(f,domain=domain,caps=caps,ticks=ticks,pairs=pairs,names=names,
                            pos=pos,quat=quat,distance=distance,device=device_name())


def _manifold(reference):
    return np.zeros_like(reference),np.zeros_like(reference,dtype=int),np.zeros((*reference.shape,3))


def _add(manifold,lookup,t,pair,dist,normal):
    key = tuple(sorted(pair))
    j = lookup.get(key)
    if j is None or dist>=0:
        return
    depth,count,normals = manifold
    count[t,j] += 1
    if dist<depth[t,j]:
        depth[t,j] = dist
        # All directions point from the lower geom ID to the higher one.
        normals[t,j] = normal if pair[0]==key[0] else -normal


def _poses(m,pos,quat):
    from mujoco_warp._src.io import _quat_to_mat
    if mj.__version__!='4.1.0':
        raise ValueError('Compare contacts to the locked 4.1 native engine')
    d = mj.MjData(m)
    mj.mj_kinematics(m,d)
    for t in range(len(pos)):
        d.geom_xpos[:] = pos[t]
        d.geom_xquat[:] = quat[t]
        d.geom_xmat[:] = _quat_to_mat(quat[t]).reshape(-1,9)
        yield d


def _native_manifold(m,lookup,pos,quat,reference):
    # Only geom transforms, not the dynamic body BVH, were saved. Bypass that
    # acceleration structure for this offline query. Verify pair membership
    # against the independent signed-distance oracle for every single frame.
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MIDPHASE
    result = _manifold(reference)
    for t,d in enumerate(_poses(m,pos,quat)):
        mj.mj_collision(m,d)
        for c in d.contact:
            _add(result,lookup,t,c.geom,c.dist,c.frame[:3])
    np.testing.assert_array_equal(result[0]<0,reference<0)
    return result


def _normal_report(oracle,candidate) -> dict:
    z,n,normal = oracle
    dz,dn,direction = candidate
    shared = (z<0)&(dz<0)
    a,b = normal[shared],direction[shared]
    scale = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if not len(scale) or not np.all(np.isfinite(scale)&(scale>0)):
        raise ValueError('Missing or invalid normals')
    angle = np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/scale,-1.,1.)))
    index = int(np.argmax(angle))
    row,col = (int(axis[index]) for axis in np.nonzero(shared))
    worst = dict(row=row,col=col,native_normal=a[index].tolist(),warp_normal=b[index].tolist(),
                 native_um=float(1e6*z[row,col]),warp_um=float(1e6*dz[row,col]),
                 native_points=int(n[row,col]),warp_points=int(dn[row,col]))
    return dict(shared=len(angle),worst=worst,median_deg=float(np.median(angle)),p95_deg=float(np.percentile(angle,95)),
                max_deg=float(angle.max()),opposed=int((angle>=90.).sum()),above_one_deg=int((angle>1.).sum()),
                count_mismatches=int((n[shared]!=dn[shared]).sum()),
                mean_abs_depth_um=float(1e6*np.abs(z[shared]-dz[shared]).mean()))


def audit(path, batch, *, normals=False, interface='grip'):
    import mujoco_warp as mw
    import warp as wp
    with np.load(path) as a:
        caps = bool(a['caps'])
        cfg = windows.station(json.loads(str(a['domain'])),2. if caps else 0.,False,caps,caps)
        pos,quat,pairs,ticks,names,reference = (a[k] for k in ('pos','quat','pairs','ticks','names','distance'))
    m,_ = cfg.build()
    if list(names)!=[m.geom(i).name for i in range(m.ngeom)]:
        raise ValueError('Candidate geometry order differs from reference')
    shifts = np.zeros(len(ticks),dtype=int)
    if interface=='fork-sweep':
        # Offline robustness test, not a physical trajectory. Move the entire
        # basket along world Z, never its individual collision patches.
        offsets = np.array([-120,-60,-30,-15,-8,-4,-2,-1,0,1,2,4,8,15,30,60,120])
        start = windows.WINDOWS['switch']
        ids = np.flatnonzero((ticks>=start)&(ticks<start+windows.LENGTH))
        shifts = np.tile(offsets,len(ids))
        ids = np.repeat(ids,len(offsets))
        pos,quat,ticks = pos[ids],quat[ids],ticks[ids]
        basket = m.geom_bodyid==m.body('basket').id
        pos[:,basket,2] += shifts[:,None]*1e-6
    if interface!='grip':
        targets = {'button':[('finger_pad','cap')], 'fork':[('basket_base','fork'),('basket_base','fork_b')]}
        pairs = np.array([(m.geom(a).id,m.geom(b).id) for a,b in targets[interface.removesuffix('-sweep')]])
        reference = np.array([[mj.mj_geomDistance(m,d,a,b,.01,None) for a,b in pairs]
                              for d in _poses(m,pos,quat)])
    if np.any(m.geom_margin[pairs]) or np.any(m.geom_gap[pairs]):
        raise ValueError('Expected zero-margin contact pairs')
    lookup = {tuple(sorted(pair)):i for i,pair in enumerate(pairs)}
    manifold = _manifold(reference)
    with wp.ScopedDevice(device_name()):
        model = mw.put_model(m)
        data = mw.make_data(m,nworld=batch,nconmax=256,njmax=1024)
        for start in range(0,len(pos),batch):
            ids = np.minimum(start+np.arange(batch),len(pos)-1)
            data.geom_xpos.assign(pos[ids])
            data.geom_xquat.assign(quat[ids])
            mw.collision(model,data)
            check_capacity(data)
            n = int(data.nacon.numpy()[0])
            c = data.contact
            for i,pair,dist,frame in zip(c.worldid.numpy()[:n],c.geom.numpy()[:n],c.dist.numpy()[:n],
                                         c.frame.numpy()[:n],strict=True):
                if start+i<len(pos):
                    _add(manifold,lookup,start+i,pair,dist,frame[0])
    found = manifold[0]<0
    def examples(mask):
        labels = ('finger','handle') if interface=='grip' else ('geom1','geom2')
        return [dict(tick=int(ticks[i]),offset_um=int(shifts[i]),**{k:str(names[g]) for k,g in zip(labels,pairs[j],strict=True)},
                     distance_um=float(reference[i,j]*1e6)) for i,j in zip(*np.nonzero(mask),strict=True)]
    report: dict = dict(frames=len(ticks),pairs=len(pairs),penetrating=int((reference<0).sum()),
                        reported=int(found.sum()),missed=examples((reference<0)&~found),
                        false_contacts=examples((reference>0)&found))
    if normals:
        native = _native_manifold(m,lookup,pos,quat,reference)
        angles = _normal_report(native,manifold)
        if interface in ('fork','fork-sweep'):
            # In these seated poses the basket rests above the two rails. A
            # disagreement alone doesn't say which direction is unphysical.
            sign = np.where(pairs[:,0]>pairs[:,1],1.,-1.)
            for label,(depth,_,directions) in [('native',native),('warp',manifold)]:
                downward = (depth<0)&(directions[:,:,2]*sign<0)
                angles[label+'_downward'] = int(downward.sum())
                angles[label+'_downward_max_um'] = float(-1e6*depth[downward].min(initial=0.))
        worst = angles['worst']
        row = worst.pop('row')
        worst['tick'] = int(ticks[row])
        worst['offset_um'] = int(shifts[row])
        worst['geoms'] = [str(names[g]) for g in sorted(pairs[worst.pop('col')])]
        report['normals'] = angles
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--batch',type=int,default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record',action='store_true')
    mode.add_argument('--check',type=Path)
    parser.add_argument('--caps',action='store_true')
    parser.add_argument('--normals',action='store_true',help='Compare deepest contact normals vs native 4.1')
    parser.add_argument('--interface',choices=('grip','button','fork','fork-sweep'),default='grip')
    parser.add_argument('--strict',action='store_true',help='Fail on missing/spurious pairs or opposing normals')
    args = parser.parse_args()
    if args.record:
        if args.strict or args.normals or args.interface!='grip':
            parser.error('--strict, --normals and --interface require --check')
        for case in (2,3):
            if (args.root/f'turn{case}.npz').exists():
                raise FileExistsError(args.root/f'turn{case}.npz')
        for case in (2,3):
            record(args.root,case,caps=args.caps)
        return
    import mujoco_warp as mw
    import warp as wp
    from mujoco_warp._src import collision_gjk
    if args.batch<1 or args.caps:
        parser.error('Expected a positive batch; --caps applies only when recording')
    # Match mjlab's forward-only kernels and reuse its compilation cache.
    wp.config.enable_backward = False
    code = Path(collision_gjk.__file__).read_bytes()
    report: dict = dict(mujoco=mj.__version__,mjwarp=mw.__version__,warp=wp.__version__,device=device_name(),
                  batch=args.batch,interface=args.interface,gjk_sha256=hashlib.sha256(code).hexdigest(),cases={})
    for case in (2,3):
        path = args.root/f'turn{case}.npz'
        result = audit(path,args.batch,normals=args.normals,interface=args.interface)
        result['reference_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['cases'][case] = result
        print(case,{k:len(v) if isinstance(v,list) else v for k,v in result.items()},flush=True)
    with args.check.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    if args.strict:
        for case in report['cases'].values():
            opposite = args.normals and case['normals']['max_deg']>=90.
            if opposite or case['missed'] or case['false_contacts'] or not case['penetrating']:
                raise SystemExit('Contact parity failed; see '+str(args.check))


if __name__=='__main__':
    main()
