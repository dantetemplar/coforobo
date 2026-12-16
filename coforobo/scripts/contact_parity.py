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


def audit(path, batch):
    import mujoco_warp as mw
    import warp as wp
    with np.load(path) as a:
        caps = bool(a['caps'])
        cfg = windows.station(json.loads(str(a['domain'])),2. if caps else 0.,False,caps,caps)
        pos,quat,pairs,ticks,names,reference = (a[k] for k in ('pos','quat','pairs','ticks','names','distance'))
    m,_ = cfg.build()
    if list(names)!=[m.geom(i).name for i in range(m.ngeom)]:
        raise ValueError('Candidate geometry order differs from reference')
    if np.any(m.geom_margin[pairs]) or np.any(m.geom_gap[pairs]):
        raise ValueError('Expected zero-margin contact pairs')
    lookup = {tuple(sorted(pair)):i for i,pair in enumerate(pairs)}
    found = np.zeros_like(reference,dtype=bool)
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
            for i,pair,dist in zip(c.worldid.numpy()[:n],c.geom.numpy()[:n],c.dist.numpy()[:n],strict=True):
                k = lookup.get(tuple(sorted(pair)))
                if k is not None and start+i<len(pos) and dist<0:
                    found[start+i,k] = True
    def examples(mask):
        return [dict(tick=int(ticks[i]),finger=str(names[pairs[j,0]]),handle=str(names[pairs[j,1]]),
                     distance_um=float(reference[i,j]*1e6)) for i,j in zip(*np.nonzero(mask),strict=True)]
    return dict(frames=len(ticks),pairs=len(pairs),penetrating=int((reference<0).sum()),
                reported=int(found.sum()),missed=examples((reference<0)&~found),
                false_contacts=examples((reference>0)&found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--batch',type=int,default=16)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record',action='store_true')
    mode.add_argument('--check',type=Path)
    parser.add_argument('--caps',action='store_true')
    parser.add_argument('--strict',action='store_true',help='Fail on any missed or spurious penetration')
    args = parser.parse_args()
    if args.record:
        if args.strict:
            parser.error('--strict requires --check')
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
                  batch=args.batch,gjk_sha256=hashlib.sha256(code).hexdigest(),cases={})
    for case in (2,3):
        path = args.root/f'turn{case}.npz'
        result = audit(path,args.batch)
        result['reference_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['cases'][case] = result
        print(case,{k:len(v) if isinstance(v,list) else v for k,v in result.items()},flush=True)
    with args.check.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    if args.strict and any(c['missed'] or c['false_contacts'] or not c['penetrating'] for c in report['cases'].values()):
        raise SystemExit('Contact parity failed; see '+str(args.check))


if __name__=='__main__':
    main()
