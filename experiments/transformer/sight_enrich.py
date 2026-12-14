"""Synthetic binocular supervision with two offline IK targets, not physical successes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.world.motion import ik
from coforobo.world.pickup_bc import place
from coforobo.world.pickup_motion import arm_bounds, home_pose, wrist_pose
from experiments.common.cell_data import pack, unpack
from experiments.common.cell_teacher import save
from experiments.common.cell_view import Eyes
from experiments.common.palm_press import OPEN
from experiments.common.press_cell import Station
from experiments.stable.stable_sight import crop


def labels(m,env):
    start = home_pose(m)
    left = wrist_pose(m,start,m.qpos0[53:56],env.pose[2])
    seed = start.copy()
    seed[38:45] = [-.2,-.25,.84,.5,-1.3,0.,-.1]
    seed[45:52] = OPEN
    limits = arm_bounds(m,'right')
    limits[1,1] = .42
    rotation = Rotation.from_euler('ZXZ',[25.,-90.,16.],degrees=True).as_matrix()
    goal = np.r_[env.park,1.039]+[0.,0.,.065]-rotation @ [.100,.0365,0.]
    right = ik(m,seed,'right','right_hand_mount',goal,rotation,bounds=limits,
               orientation_weight=.1,seed_weight=.0001)
    return left[24:31],right[38:45]


def references(root):
    rows = []
    for seed in (831091,821041,821042):
        with np.load(root.parent/'hold_01'/f's{seed}'/'world.npz') as data:
            rows.append(data['qpos'][:500:100,:52])
    return np.stack(rows)


def collect(root,folder,start,count):
    folder.mkdir(exist_ok=False,parents=True)
    cfg = Station.draw(start)
    m,bed = cfg.build()
    # Check sparse label conventions against archived full IK on the smoke shard.
    with np.load(root/'smoke/examples.npz') as data:
        for i,key in enumerate(data['seeds']):
            env = Station.draw(int(key))
            place(m,env.pose[:3])
            a,b = labels(m,env)
            np.testing.assert_allclose(a,data['goals'][i,320,17:24],atol=2.e-6)
            np.testing.assert_allclose(b,data['right'][i],atol=2.e-6)
    refs = references(root)
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba,m.geom('handle').rgba,m.geom('counter').rgba]
    neutral = [v[:3].copy()/(cfg.tint[::-1] if i==2 else cfg.tint) for i,v in enumerate(colors)]
    eyes = Eyes(m)
    rows = []
    try:
        for key in range(start,start+count):
            if not 0<=key<1000000000:
                raise ValueError('Reserved seed')
            env = Station.draw(key)
            place(m,env.pose[:3])
            m.qpos0[60:62] = env.park
            m.body('grinder').pos[:2] = [.416,.265]+np.asarray(env.pose[3:])
            m.light_diffuse[:] = light*env.light
            for i,v in enumerate(colors):
                v[:3] = neutral[i]*(env.tint[::-1] if i==2 else env.tint)
            left,right = labels(m,env)
            # Matched robot motion for neighboring examples. No target-dependent
            # arm motion in the eye images, no leaked reset data in the features.
            motion = np.random.default_rng([key//2,712])
            noise = np.random.default_rng([key,532])
            reference = refs[motion.integers(len(refs))]
            frames = []
            for k,body in enumerate(reference):
                q = m.qpos0.copy()
                q[:52] = body
                if k:
                    q[55] -= .000019
                    q[:2] += motion.normal(0.,.00005,2)
                    q[22:24] += motion.normal(0.,.00015,2)
                raw = eyes.frame(q,bed.surface(),0.,k*100).rgb
                frames.append(crop(unpack(pack(raw,env.noise,noise))))
            rows.append((key,left,right,frames))
            if len(rows)%32==0:
                print(key,len(rows),flush=True)
    finally:
        eyes.close()
    seeds,left,right,rgb = zip(*rows)
    with (folder/'examples.npz').open('xb') as f:
        np.savez_compressed(f,seeds=seeds,left=left,right=right,rgb=rgb)
    save(folder/'info.json',dict(start=start,count=count,physical_trials=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('start',type=int)
    p.add_argument('count',type=int)
    collect(**vars(p.parse_args()))
