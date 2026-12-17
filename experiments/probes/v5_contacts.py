"""Read-only Warp collision attribution. Never integrates reduced contact sets."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import mujoco as mj
import numpy as np
import torch

from coforobo.expert.v5 import Reach, verify_runtime


def inspect_worlds(w,repeats,*,groups_only=False):
    from mujoco_warp._src import collision_driver as cd
    sim = w.sim
    model,m,d = sim.mj_model,sim.wp_model,sim.wp_data
    wp = w.wp
    ctx = cd.prepare_collision_context(m,d)
    d.ncollision.zero_()
    cd.nxn_broadphase(m,d,ctx)
    n = int(wp.to_torch(d.ncollision)[0].item())
    if n>d.naconmax:
        raise RuntimeError('Broadphase overflow')
    buffers = [wp.to_torch(a) for a in (ctx.collision_pair,ctx.collision_pairid,ctx.collision_worldid)]
    saved = [b[:n].clone() for b in buffers]
    pairs = [tuple(row) for row in saved[0].tolist()]
    counts = Counter(pairs)
    # Capture only narrowphase. Replay the exact same candidate buffers, filtering
    # one group at a time; contact output never reaches any solver or controller.
    with wp.ScopedCapture() as capture:
        d.nacon.zero_()
        cd._narrowphase(m,d,ctx)
    def launch():
        wp.capture_launch(capture.graph)
    launch()
    accepted = int(w.nacon[0].item())
    if accepted>d.naconmax or w.overflow.any():
        raise RuntimeError('Narrowphase overflow')
    contacts = Counter(tuple(sorted(row)) for row in wp.to_torch(d.contact.geom)[:accepted].tolist())

    def measure(keep):
        idx = torch.tensor([i for i,pair in enumerate(pairs) if keep(pair)],device=w.qpos.device,dtype=torch.long)
        for dst,src in zip(buffers,saved,strict=True):
            dst[:len(idx)].copy_(src.index_select(0,idx))
        wp.to_torch(d.ncollision).fill_(len(idx))
        launch()
        times = []
        for _ in range(3):
            start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                launch()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end)*1000/repeats)
        return median(times)

    def name(i):
        g = model.geom(i)
        return (g.name or model.body(int(g.bodyid[0])).name+'#'+str(i))+'('+mj.mjtGeom(int(g.type[0])).name.removeprefix('mjGEOM_')+')'
    for _ in range(3):
        measure(lambda p:True)
    full = measure(lambda p:True)
    empty = measure(lambda p:False)
    def group(pair):
        names = [name(i) for i in pair]
        if any(v.startswith('palm_band_') for v in names) and any(v.startswith('wood_') for v in names):
            return 'palm-tamper'
        if any('hand_' in v or 'finger_pad' in v for v in names):
            if any(v.startswith('sleeve_') for v in names):
                return 'hand-handle'
            if any(v.startswith(('wood_','tamper_')) for v in names):
                return 'hand-tamper'
            return 'hands-other'
        if any(v.startswith('mat(') for v in names):
            return 'mat-handle' if any(v.startswith('sleeve_') for v in names) else 'mat-other'
        if all('_link#' in v or 'pelvis#' in v for v in names):
            return 'body-self'
        return 'other'
    groups = {}
    for g in sorted(set(map(group,pairs))):
        groups[g] = dict(candidates=sum(group(p)==g for p in pairs),
                         alone_us=measure(lambda p:group(p)==g),without_us=measure(lambda p:group(p)!=g))
    rows = []
    for p,c in counts.most_common(0 if groups_only else None):
        baseline = measure(lambda q:True)
        without = measure(lambda q:q!=p)
        rows.append(dict(pair=' / '.join(map(name,p)),candidates=c,contacts=contacts[tuple(sorted(p))],
                         saved_us=round(baseline-without,2)))
    again = measure(lambda p:True)
    return dict(worlds=sim.num_envs,narrow_us=full,repeat_us=again,empty_us=empty,candidates=n,contacts=accepted,
                groups=groups,pairs=sorted(rows,key=lambda a:a['saved_us'],reverse=True))


def main():
    import warp as wp
    from coforobo_h2 import drives

    from coforobo.env.bare import BareStation
    from coforobo.physics import Worlds
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worlds',type=int,default=128)
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--episode',type=Path)
    p.add_argument('--groups-only',action='store_true')
    p.add_argument('--frames',type=int,nargs='+',default=[75,230,480])
    args = p.parse_args()
    if not 1<=args.worlds<=256 or not 1<=args.repeats<=100:
        p.error('Outside diagnostic budget')
    verify_runtime()
    wp.init()
    stream = torch.cuda.Stream()
    with torch.no_grad(),torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        if args.episode:
            info = json.loads((args.episode/'result.json').read_text())
            model,bed = BareStation.from_record(info['domain']).build()
            drives.apply(model)
            bed.apply(model,0.)
            w = Worlds(model,args.worlds,'cuda:0')
            with np.load(args.episode/'render.npz') as data:
                poses = data['qpos']
            # Geometric diagnostic only: same recorded pose in each lane. No
            # material evolution, sensor replay, contact forces or audit claims.
            for i in args.frames:
                w.sim.reset()
                w.qpos.copy_(w.qpos.new_tensor(poses[i]))
                w.sim.forward()
                print(json.dumps(dict(frame=i,**inspect_worlds(w,args.repeats,groups_only=args.groups_only))),flush=True)
        else:
            env = Reach(args.worlds,4217)
            torch.manual_seed(4217)
            x = env.reset(1.)
            for _ in range(3):
                env.step(x.new_zeros(args.worlds,28),33)
            env.check()
            print(json.dumps(inspect_worlds(env.w,args.repeats,groups_only=args.groups_only)))


if __name__=='__main__':
    main()
