"""Deep-overlap control from MJWarp #1982, comment 7775081495 (M-Colley).

Inscribed radii sum to 1.9 times the scale; centre distances never exceed
1.55 times the scale. All worlds must therefore intersect. Do not mix this
synthetic CCD stress test with the physical teacher success criteria.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp
from mujoco_warp._src.collision_driver import prepare_collision_context

from coforobo.physics import SplitStep, check_capacity, device_name


def sweep(tolerance,iterations):
    rng = np.random.default_rng(789)
    v = rng.normal(size=(4096,3))
    v = v/np.linalg.norm(v,axis=1,keepdims=True)*rng.uniform(.65,1.55,size=(4096,1))
    q = rng.normal(size=(4096,4))
    q /= np.linalg.norm(q,axis=1,keepdims=True)
    rows = []
    with wp.ScopedDevice(device_name()):
        for scale in (.001,.005,.01,.1,1.):
            xml = f'''<mujoco><option ccd_iterations="{iterations}" ccd_tolerance="{tolerance}"/>
              <worldbody><geom type="ellipsoid" size="{scale*1.1} {scale} {scale*1.5}"/>
              <body><freejoint/><geom type="ellipsoid" size="{scale} {scale*1.25} {scale*.9}" mass="1"/>
              </body></worldbody></mujoco>'''
            m = mj.MjModel.from_xml_string(xml)
            model = mw.put_model(m)
            data = mw.make_data(m,nworld=len(v),nconmax=2,njmax=32)
            data.qpos.assign(np.c_[v*scale,q].astype('f'))
            mw.fwd_kinematics(model,data)
            ctx = prepare_collision_context(model,data)
            # The stock 24-edge horizon can overflow in the high-iteration test.
            ctx.epa_horizon = wp.empty((data.naccdmax,64),dtype=int)
            mw.collision(model,data,ctx=ctx)
            check_capacity(data)
            n = int(data.nacon.numpy()[0])
            ids = data.contact.worldid.numpy()[:n]
            dist = data.contact.dist.numpy()[:n]
            normals = data.contact.frame.numpy()[:n,0]
            if not (np.isfinite(dist).all() and (dist<0).all() and np.isfinite(normals).all()):
                raise ValueError('Invalid penetration or normal')
            rows.append(dict(scale=scale,worlds=len(v),missed=len(v)-len(np.unique(ids))))
    return dict(tolerance=tolerance,iterations=iterations,scales=rows,missed=sum(r['missed'] for r in rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    wp.config.enable_backward = False
    report = dict(physics=SplitStep('mjlab').provenance(),horizon=64,
                  demanding=sweep(1e-10,128),station_options=sweep(1e-6,35))
    with args.output.open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(report)
