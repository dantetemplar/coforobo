"""Nonlinear distributed tactile correction in motor units. Offline teacher only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pair_feedback import Arms, Coupling
from experiments.grip.train_pair_feedback import rows,augment,project


def matrix(row,arms,repeats,seed):
    x,y,inverse,_ = augment(row,arms,repeats,seed)
    frames = np.tile(row['frames'],(repeats,1,1,1))
    points = np.tile(row['y'],(repeats,1,1))
    basis = np.tile(row['basis'],(repeats,1,1))
    lever = project(frames[:,1],points[:,1,:3])*.001
    # Local linear loss maps only TRAINING errors onto the actual contact
    # tangent plane. This matrix is neither saved nor evaluated at runtime.
    a,b,c = lever.T
    zero = np.zeros_like(a)
    cross = np.stack([zero,-c,b,c,zero,-a,-b,a,zero],axis=1).reshape(-1,3,3)
    jac = np.linalg.pinv(inverse)
    xy = basis[:,:2] @ (jac[:,:3]-cross @ jac[:,3:])
    normal = basis[:,:2] @ jac[:,3:]
    metric = np.concatenate((xy,.085*normal,.25*jac[:,2:3]),axis=1)
    return x,y,metric


def fit(data,arms,epochs):
    blocks = [matrix(r,arms,4,83633+i) for i,r in enumerate(data)]
    x,y,metric = [np.concatenate(t) for t in zip(*blocks,strict=True)]
    del blocks
    mu = x.mean(axis=0)
    floor = np.r_[np.full(12,.15),np.tile(np.repeat([.00025,.025,.12],[14,14,66]),3)]
    scale = np.maximum(x.std(axis=0),floor)
    z = ((x-mu)/scale).clip(-6.,6.)
    design = np.column_stack((z,np.ones(len(x))))
    ridge = np.diag(np.repeat([.1,70.,0.],[12,z.shape[1]-12,1]))
    params = np.linalg.solve(design.T@design+ridge,design.T@y)
    model = Coupling()
    model.direct.weight.data.copy_(torch.tensor(params[:-1].T))
    model.direct.bias.data.copy_(torch.tensor(params[-1]))
    example,target,loss_matrix = [torch.as_tensor(v,dtype=torch.float32) for v in (z,y,metric)]
    opt = torch.optim.AdamW([{'params':model.direct.parameters(),'lr':.00015},
                             {'params':model.adjust.parameters(),'lr':.002}],weight_decay=.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00002)
    for epoch in range(epochs):
        idx = torch.randint(len(z),(384,))
        batch = example[idx]+torch.randn(384,294)*.01
        pred = model(batch)
        diff = pred-target[idx]
        physical = (loss_matrix[idx] @ diff.unsqueeze(-1)).squeeze(-1)
        loss = F.smooth_l1_loss(physical,torch.zeros_like(physical),beta=.1)
        loss += .02*F.smooth_l1_loss(pred,target[idx],beta=.35)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (epoch+1)%500==0:
            print('step',epoch+1,float(loss.detach()),flush=True)
    return mu,scale,model.eval()


def train(root,base,dest,epochs,gain):
    torch.manual_seed(5129)
    torch.set_num_threads(1)
    arms = Arms()
    data = list(rows(root,arms,('stroke?','vstroke?','tstroke?','ustroke?','pstroke?','together?',
                               'tuned?','sides0_?','sides1_?')))
    test = list(rows(root,arms,('adaptiveb[4567]',)))
    if not test or set(r['seed'] for r in data)&set(r['seed'] for r in test):
        raise ValueError('Require disjoint scenes')
    mu,scale,model = fit(data,arms,epochs)
    stats = {}
    with torch.no_grad():
        for row in test:
            x,y,m = matrix(row,arms,1,0)
            pred = model(torch.tensor(((x-mu)/scale).clip(-6.,6.),dtype=torch.float32)).numpy()
            scores = {}
            for key,err in (('initial',y),('estimate',y-pred)):
                response = np.linalg.norm(project(m,err)[:,:2],axis=1)
                scores[key] = np.percentile(response,[50,95,100]).tolist()
            stats[row['name']] = scores
            print(row['name'],scores,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(dict(base=str(base),sha256=digest(base),relative=True,gain=gain,coupling=model.state_dict(),
                        mean=torch.tensor(mu),scale=torch.tensor(scale)),f)
    save(dest/'fit.json',dict(train=[r['name'] for r in data],seeds=sorted(set(r['seed'] for r in data)),
                              tests=stats,epochs=epochs,gain=gain,diagnostic='first-order, not physical'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--epochs',type=int,default=3000)
    p.add_argument('--gain',type=float,default=.012)
    train(**vars(p.parse_args()))
