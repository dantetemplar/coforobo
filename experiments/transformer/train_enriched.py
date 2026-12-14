"""Expand direct eye-to-joint supervision without changing motor or station networks."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import Dino,digest
from experiments.common.cell_teacher import save
from experiments.common.policy import OUT
from experiments.stable.stable_sight import features,patches,WIDTHS
from experiments.stable.train_stable_sight import compress,metric,error


def data(root):
    rgb,targets,keys = [],[],[]
    # Old and new train sets, old validation for selection, untouched new test last.
    for tag,i in [*(('shard',j) for j in range(4)),*(('eyes',j) for j in range(4)),('shard',4),('eyes',4)]:
        with np.load(root/f'{tag}{i}'/'examples.npz') as w:
            left = w['left'] if tag=='eyes' else w['goals'][:,320,17:24]
            targets.append(np.stack([left,w['right']],axis=1))
            keys.extend(w['seeds'].tolist())
            rgb.append(w['rgb'])
    n = sum(map(len,rgb[:8]))
    v = n+len(rgb[-2])
    if n!=1536 or len(keys)!=len(set(keys)) or max(keys)>=1000000000:
        raise ValueError('Different supervision or duplicate reset')
    return np.vstack(rgb).reshape(-1,2,144,176,3),np.vstack(targets),keys,n,v


def pooled(x):
    # Keep one early sample and two independent means; only during fitting.
    # All evaluations use all five separate predictions, as before.
    y = x.reshape(-1,5,x.shape[-1])
    return np.stack((y[:,0],y[:,1:3].mean(1),y[:,3:].mean(1)),axis=1).reshape(-1,x.shape[-1])


def fit(region,rgb,z,code,basis,n,v,archive):
    fine,coarse = features(rgb,z,region)
    width = WIDTHS[region]
    joint = np.hstack((fine,coarse))
    mu = joint[:5*n].mean(0)
    x = pooled(joint[:5*n])-mu
    target = np.repeat(code[:n],3,axis=0)
    cut = fine.shape[1]
    norm = np.array([np.linalg.norm(t)/np.sqrt(len(x)) for t in (x[:,:cut],x[:,cut:])])
    val = joint[5*n:5*v]-mu
    best = None
    candidates = []
    for gain in (.1,.3):
        scale = np.repeat([1./norm[0],gain/norm[1]], [cut,joint.shape[1]-cut]).astype('f')
        f = x*scale
        gram = (f@f.T).astype(float)
        cross = ((val*scale)@f.T).astype(float)
        for ridge in (.01,.001,.0001):
            a = gram.copy()
            a.flat[::len(a)+1] += ridge
            alpha = np.linalg.solve(a,target)
            pred = (cross@alpha).reshape(-1,5,width)
            mse = float(np.mean((pred.mean(1)-code[n:v])**2))
            candidates.append(dict(gain=gain,ridge=ridge,mse=mse,
                                   stats=error(pred.mean(1),(code[n:v],basis),width)))
            if best is None or mse<best[0]:
                w = ((f.T@alpha)*scale[:,None]).astype('f')
                best = (mse,w,len(candidates)-1)
    _,w,selected = best
    result = dict(selected=selected,candidates=candidates)
    for name,mean,weight in [('old',archive[f'mean{region}'],archive[f'w{region}']),('new',mu,w)]:
        output = ((joint[5*v:]-mean)@weight).reshape(-1,5,width)
        result[name] = dict(mean5=error(output.mean(1),(code[v:],basis),width),
                            first=error(output[:,0],(code[v:],basis),width))
        print(region,name,result[name]['mean5'],flush=True)
    return mu,w,result


def train(root,source,dest,gpu):
    dest.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    rgb,y,keys,n,v = data(root)
    with np.load(root/'visual1'/'supervision.npz') as w:
        np.testing.assert_array_equal(keys[:512],w['seeds'][:512])
        legacy = w['latent'][:512]
    with np.load(root/'visual1'/'visual.npz') as w:
        archive = dict(w)
    model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    bases = []
    for j,(region,slots) in enumerate(((0,slice(0,3)),(2,slice(5,7)))):
        fk = metric(model,region,y[:,j])
        code,basis = compress(fk,512,WIDTHS[region])
        # SVD sign convention is not portable across BLAS implementations.
        orientation = np.sign((code[:512]*legacy[:,slots]).sum(0))
        code *= orientation
        basis *= orientation
        np.testing.assert_allclose(code[:512],legacy[:,slots],atol=1.e-7)
        bases.append((region,code,basis))
    print('train',n,'val',v-n,'test',len(keys)-v,flush=True)
    encoder = Dino()
    if gpu:
        encoder.accelerate(graph=False)
    z = []
    for i in range(0,len(rgb),10):
        z.append(patches(encoder,rgb[i:i+10]))
        if i%1000==0:
            print('encoded',i,flush=True)
    tokens = np.concatenate(z)
    del z,encoder
    reports = []
    for region,code,basis in bases:
        mu,w,metrics = fit(region,rgb,tokens,code,basis,n,v,archive)
        archive[f'mean{region}'] = mu
        archive[f'w{region}'] = w
        reports.append(metrics)
    with (dest/'visual.npz').open('xb') as f:
        np.savez_compressed(f,**archive)
    state = torch.load(source,map_location='cpu',weights_only=True)
    prior = state['visual']
    if prior!=digest(root/'visual1'/'visual.npz'):
        raise ValueError('Different source visual map')
    state['visual'] = digest(dest/'visual.npz')
    with (dest/'actor.pt').open('xb') as f:
        torch.save(state,f)
    save(dest/'fit.json',dict(train=n,validation=v-n,test=len(keys)-v,source=digest(source),
                              old_visual=prior,new_visual=state['visual'],reports=reports))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','source','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('--gpu',action='store_true')
    train(**vars(p.parse_args()))
