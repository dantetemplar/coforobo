"""Synthetic reset images for the new tool; retain the shared visual motor coordinates.

Only offline resets use a fixture pose. Train on the same 512 motor targets as
visual1, render the actual tilted tool, and keep the last 64 scenes separate.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import Dino,digest
from coforobo.world.pickup_bc import place
from experiments.common.bare import BareStation,rest_pose
from experiments.common.cell_data import pack,unpack
from experiments.common.cell_teacher import save
from experiments.common.cell_view import Eyes
from experiments.transformer.sight_enrich import references
from experiments.stable.stable_sight import crop,patches,features
from experiments.stable.train_stable_sight import compress,metric,error,fit


def collect(root,dest,index):
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(root/f'shard{index}/examples.npz') as data:
        seeds = data['seeds']
        left = data['goals'][:,320,17:24]
    if max(seeds)>=10**9:
        raise ValueError('Reserved seed')
    cfg = BareStation.draw(int(seeds[0]))
    m,bed = cfg.build()
    refs = references(root)
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba,m.geom('handle').rgba,m.geom('counter').rgba]
    neutral = [v[:3].copy()/(cfg.tint[::-1] if i==2 else cfg.tint) for i,v in enumerate(colors)]
    eyes = Eyes(m)
    rows = []
    try:
        for seed in seeds:
            scene = BareStation.draw(int(seed))
            place(m,scene.pose[:3])
            m.qpos0[53:60] = rest_pose(m)
            m.qpos0[60:62] = scene.park
            m.body('grinder').pos[:2] = [.416,.265]+np.asarray(scene.pose[3:])
            m.light_diffuse[:] = light*scene.light
            for i,v in enumerate(colors):
                v[:3] = neutral[i]*(scene.tint[::-1] if i==2 else scene.tint)
            noise = np.random.default_rng([seed,385])
            ref = refs[noise.integers(len(refs))]
            frames = []
            for k,robot in enumerate(ref):
                q = m.qpos0.copy()
                q[:52] = robot
                if k:
                    q[:2] += noise.normal(0.,.00005,2)
                    q[22:24] += noise.normal(0.,.00015,2)
                image = eyes.frame(q,bed.surface(),0.,100*k).rgb
                frames.append(crop(unpack(pack(image,scene.noise,noise))))
            rows.append(frames)
            if len(rows)%32==0:
                print(index,len(rows),flush=True)
    finally:
        eyes.close()
    with (dest/'images.npz').open('xb') as f:
        np.savez_compressed(f,rgb=rows,seeds=seeds,left=left)


def train(root,folder,dest,gpu):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(root/'visual1/supervision.npz') as w:
        latent,n,seeds = w['latent'],int(w['train']),w['seeds']
    with np.load(root/'visual1/visual.npz') as w:
        params = dict(w)
    encoder = Dino()
    if gpu:
        encoder.accelerate(graph=False)
    images,targets,keys = [],[],[]
    for i in range(5):
        with np.load(folder/f'eyes{i}/images.npz') as w:
            images.append(w['rgb'])
            targets.append(w['left'])
            keys.extend(w['seeds'])
    np.testing.assert_array_equal(keys,seeds)
    if n!=512 or len(set(keys))!=576 or max(keys)>=10**9:
        raise ValueError('Unexpected split')
    m = mj.MjModel.from_xml_path(str(root.parent.parent/'wbc_pickup_h2.xml'))
    code,basis = compress(metric(m,0,np.vstack(targets)),n,3)
    signs = np.sign((code[:n]*latent[:n,:3]).sum(0))
    code *= signs
    basis *= signs
    np.testing.assert_allclose(code,latent[:,:3],atol=1.e-7)
    rgb = np.vstack(images).reshape(-1,2,144,176,3)
    z = np.concatenate([patches(encoder,rgb[k:k+8]) for k in range(0,len(rgb),8)])
    x = np.hstack(features(rgb,z,0))
    prior = ((x-params['mean0']) @ params['w0']).reshape(-1,5,3)
    mu,w,updated,stats = fit(0,n,rgb,z,code,basis)
    params.update(mean0=mu,w0=w)
    with (dest/'visual.npz').open('xb') as f:
        np.savez_compressed(f,**params)
    report = dict(train=n,validation=len(keys)-n,scope='synthetic validation; not physical tests',
                  before=error(prior[n:].mean(1),(code[n:],basis),3),
                  after=error(updated[n:].mean(1),(code[n:],basis),3),selection=stats,
                  parent=digest(root/'visual1/visual.npz'),visual=digest(dest/'visual.npz'))
    save(dest/'fit.json',report)
    print(report['before'],report['after'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument('--index',type=int,choices=range(5))
    task.add_argument('--fit',type=Path)
    p.add_argument('--gpu',action='store_true')
    args = p.parse_args()
    if args.fit:
        train(args.root,args.folder,args.fit,args.gpu)
    else:
        collect(args.root,args.folder/f'eyes{args.index}',args.index)
