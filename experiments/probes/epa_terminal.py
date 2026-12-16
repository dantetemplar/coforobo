"""Reproduce missed rail / false button contacts without rerunning the teacher.

These float32 inputs are the last pre-integration transforms from the CPU
Turn2/Turn3 'best' failures. The benchmark isolates the two collision geoms;
it never advances physics or changes an episode acceptance test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp
from mujoco_warp._src.io import _quat_to_mat

from coforobo.env.bare import BareStation
from coforobo.physics import SplitStep, check_capacity, device_name

CASES = {
    'rail': ('fork','basket_base',
             [[.4220053553581238,.2864660918712616,1.15910005569458],
              [.41350942850112915,.26665884256362915,1.1614460945129395]],
             [[0.,.7071067690849304,0.,.7071067690849304],
              [.9796745777130127,-.002212811028584838,-.0007478335173800588,-.20058000087738037]]),
    'button': ('finger_pad','cap',
               [[.3849031329154968,.18043053150177002,1.2632660865783691],
                [.397331178188324,.20760531723499298,1.2609999179840088]],
               [[-.018413901329040527,.1651170551776886,.8268753290176392,.5372846126556396],
                [.7071067690849304,-.27717697620391846,.6505174040794373,0.]]),
}


def probe(first,second,positions,quaternions):
    m,_ = BareStation.draw(17950000).build()
    ids = [m.geom(first).id,m.geom(second).id]
    other = np.ones(m.ngeom,bool)
    other[ids] = False
    m.geom_contype[other] = m.geom_conaffinity[other] = 0
    d = mj.MjData(m)
    mj.mj_kinematics(m,d)
    d.geom_xpos[ids] = np.asarray(positions,'f')
    quat = np.asarray(quaternions,'f')
    d.geom_xquat[ids] = quat
    d.geom_xmat[ids] = _quat_to_mat(quat).reshape(-1,9)
    distance = mj.mj_geomDistance(m,d,*ids,.01,None)
    with wp.ScopedDevice(device_name()):
        model = mw.put_model(m)
        data = mw.make_data(m,nworld=1,nconmax=256,njmax=1024)
        data.geom_xpos.assign(d.geom_xpos.astype('f')[None])
        data.geom_xquat.assign(d.geom_xquat.astype('f')[None])
        mw.collision(model,data)
        check_capacity(data)
        count = int(data.nacon.numpy()[0])
        geoms = data.contact.geom.numpy()[:count]
        if count and not np.all(np.sort(geoms,axis=1)==sorted(ids)):
            raise ValueError('Pair isolation failed')
        depths = data.contact.dist.numpy()[:count]*1e6
        sign = np.where(geoms[:,0]==ids[0],1.,-1.)
        z = data.contact.frame.numpy()[:count,0,2]*sign
    return dict(native_um=distance*1e6,distances_um=depths.tolist(),normal_z=z.tolist())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--strict',action='store_true')
    args = parser.parse_args()
    wp.config.enable_backward = False
    results = {name:probe(*args_) for name,args_ in CASES.items()}
    with args.output.open('x') as out:
        json.dump(dict(physics=SplitStep('mjlab').provenance(),cases=results),out,indent=2,allow_nan=False)
    print(results)
    if args.strict:
        button,rail = results['button'],results['rail']
        np.testing.assert_allclose([button['native_um'],rail['native_um']],[.720215,-3.467028],rtol=0,atol=.001)
        np.testing.assert_allclose(sorted(rail['distances_um']),[-3.398349,-3.187219],rtol=0,atol=.01)
        if button['distances_um'] or min(rail['normal_z'])<.99999:
            raise SystemExit('Incorrect button contact or rail orientation')
