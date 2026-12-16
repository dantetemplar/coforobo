"""Train the causal student from immutable, per-episode frozen feature caches."""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from coforobo.policy.visual_student import JOINTS, MEMORY, Student


def load_group(root: Path, group: dict, device='cuda'):
    items, starts = [], []
    n = 0
    def read(name):
        blob = (root/'cache'/(name+'.pt')).read_bytes()
        return torch.load(io.BytesIO(blob), weights_only=True,map_location='cpu')
    names = sorted(group)
    with ThreadPoolExecutor(max_workers=6) as pool:
        cached = list(pool.map(read,names))
    for name,item in zip(names,cached,strict=True):
        count = len(item['vision'])
        if item['report']['name'] != name or count != item['report']['decisions']:
            raise ValueError(f'Bad cache: {name}')
        starts.append(torch.full((count,),n,dtype=torch.long))
        n += count
        items.append(item)
    batch = {key:torch.cat([row[key] for row in items]).to(device) for key in ('vision','sensors','delta','valid')}
    batch['delta'] = batch['delta'][:,:,JOINTS]
    batch['history'] = history_indices(torch.cat(starts)).to(device)
    return batch


def history_indices(first):
    return torch.maximum(first[:,None],torch.arange(len(first))[:,None]-torch.arange(MEMORY-1,-1,-1))


def loss(pred, target, valid, scale):
    error = (pred-target)/scale
    term = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none',beta=.1)
    return (term.mean(-1)*valid).sum()/valid.sum().clamp_min(1)


@torch.no_grad()
def metrics(model, data, swap=False):
    model.eval()
    tokens=[]
    for i in range(0,len(data['vision']),512):
        frames = data['vision'][i:i+512]
        if swap:
            frames=frames.roll(len(frames)//2,0)
        tokens.append(model.tokens(frames,data['sensors'][i:i+512]))
    z = torch.cat(tokens)
    pred = torch.cat([model.predict(z[idx]) for idx in data['history'].split(512)])
    target = data['delta']
    valid = data['valid']
    def mae(x,k):
        return float(1000*(x[:,k]-target[:,k]).abs()[valid[:,k]].mean())
    return dict(n=len(z),mae100_mrad=mae(pred,4),mae300_mrad=mae(pred,14),hold100_mrad=mae(torch.zeros_like(pred),4),
                loss=float(loss(pred,target,valid,model.scale)))


def load_student(path, device='cuda'):
    payload = torch.load(path, weights_only=True,map_location='cpu')
    model = Student()
    model.load_state_dict(payload['student'])
    return model.eval().to(device)


def fit(root, parts, dest, epochs, corrections=None):
    torch.manual_seed(261216)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    start = time.monotonic()
    train, val = (load_group(root,parts[part]) for part in ('train','val'))
    model = Student().cuda()
    if corrections:
        model = load_student(root/'bc.pt')
        more = [torch.load(root/'labels'/(n+'.pt'),map_location='cpu',weights_only=True) for n in corrections]
        extra = {k:torch.cat([row[k] for row in more]).cuda() for k in ('vision','sensors','delta','valid')}
        if len(extra['vision']) == 0:
            raise ValueError('No verified corrections')
    else:
        model.mean.copy_(train['sensors'].mean(0))
        model.std.copy_(train['sensors'].std(0).clamp_min(.002))
        model.scale.copy_(train['delta'].square().mean(0).sqrt().clamp_min(.002))
    opt = torch.optim.AdamW(model.parameters(),lr=3e-5 if corrections else 5e-4, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5)
    best = float('inf')
    history = []
    # Compute each frame once per block, gather the causal rolling history afterward.
    count = len(train['vision'])
    for epoch in range(epochs):
        model.train()
        losses = []
        order = torch.randperm((count+31)//32,device='cuda')
        for blocks in order.split(10):
            idx = (blocks[:,None]*32 + torch.arange(32,device='cuda')).flatten()
            idx = idx[idx < count]
            unique, inverse = torch.unique(train['history'][idx],return_inverse=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = model.tokens(train['vision'][unique],train['sensors'][unique])
                output = model.predict(z[inverse])
                total = loss(output,train['delta'][idx],train['valid'][idx],model.scale)
                if corrections:
                    j = torch.randint(len(extra['vision']),(16,),device='cuda')
                    predicted = model(extra['vision'][j],extra['sensors'][j])
                    total = total + .2*loss(predicted, extra['delta'][j],extra['valid'][j],model.scale)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(total.detach())
        schedule.step()
        result = metrics(model,val)
        result.update(epoch=epoch+1,train_loss=float(torch.stack(losses).mean()),elapsed=time.monotonic()-start)
        print(result,flush=True)
        history.append(result)
        if result['loss'] < best:
            best = result['loss']
            torch.save(dict(student=model.state_dict(),epoch=epoch+1),dest)
    chosen = load_student(dest)
    return dict(history=history,train_count=count,validation=metrics(chosen,val),
                swapped=metrics(chosen,val,True),corrections=len(extra['vision']) if corrections else 0)
