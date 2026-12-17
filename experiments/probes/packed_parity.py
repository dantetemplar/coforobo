"""Compare all emitted contact points on frozen Coffee300 poses across two processes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from coforobo.env.bare import BareStation
from coforobo.expert.v5 import verify_runtime
from coforobo.physics import check_capacity


def collect(path: Path,batch: int):
    import mujoco_warp as mw
    import warp as wp
    from coforobo_h2 import drives
    from mujoco_warp._src import collision_driver as driver
    meta = json.loads((path/'result.json').read_text())
    domain = BareStation.from_record(meta['domain'])
    model,bed = domain.build()
    drives.apply(model)
    bed.apply(model,0.)
    with np.load(path/'render.npz') as data:
        poses = data['qpos'].astype('f')
    with wp.ScopedDevice('cuda:0'):
        m = mw.put_model(model)
        d = mw.make_data(model,nworld=batch,nconmax=256,njmax=1024)
        ctx = driver.prepare_collision_context(m,d)
        with wp.ScopedCapture() as capture:
            mw.fwd_kinematics(m,d)
            driver.collision(m,d,ctx=ctx)
        rows = []
        for start in range(0,len(poses),batch):
            d.qpos.assign(poses[np.minimum(start+np.arange(batch),len(poses)-1)])
            wp.capture_launch(capture.graph)
            check_capacity(d)
            n = int(d.nacon.numpy()[0])
            c = d.contact
            frame = c.worldid.numpy()[:n]+start
            row = np.column_stack((frame,c.geom.numpy()[:n],c.dist.numpy()[:n],c.pos.numpy()[:n],
                                   c.frame.numpy()[:n,0]))
            rows.append(row[frame<len(poses)])
    result = np.concatenate(rows)
    if not len(result) or not np.isfinite(result).all():
        raise ValueError('Missing or nonfinite contacts')
    # Sort away nondeterministic atomic emission order, never drop duplicates.
    result = result[np.lexsort(result.T[::-1])]
    return dict(seed=meta['seed'],frames=len(poses),points=len(result),
                poses=hashlib.sha256(poses.tobytes()).hexdigest(),
                contacts=hashlib.sha256(result.tobytes()).hexdigest())


def main():
    import warp as wp
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes',type=Path,nargs='+')
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    args = parser.parse_args()
    if not 1<=args.batch<=256:
        parser.error('Invalid batch size')
    wp.config.enable_backward = False
    runtime = verify_runtime()
    rows = [collect(p,args.batch) for p in args.episodes]
    with args.output.open('x') as out:
        json.dump(dict(runtime=runtime,batch=args.batch,episodes=rows),out,indent=2)
    if args.reference:
        expected = json.loads(args.reference.read_text())
        if expected['batch']!=args.batch or expected['episodes']!=rows:
            raise ValueError('Contact positions, normals, depths or multiplicity changed')
    print('Checked',sum(r['frames'] for r in rows),'poses,',sum(r['points'] for r in rows),'points')


if __name__=='__main__':
    main()
