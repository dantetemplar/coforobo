"""BC on aligned-contact-03. Targets sampled at the ends of the 20 ms knots."""
from __future__ import annotations

import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from coforobo.policy.visual_student import JOINTS, Student
from experiments.student.aligned_data import example
from experiments.student.fit import history_indices, loss


def load_item(root,receipt):
    blob=(root/receipt['path']).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=receipt['sha256']:
        raise ValueError(f"Digest mismatch: {receipt['path']}")
    return torch.load(io.BytesIO(blob),weights_only=True,map_location='cpu')


def knots(item):
    sensors=item['sensors']
    t=item['ticks']
    if not torch.equal(item['desired'][t-1],sensors[:,-45:]):
        raise ValueError('Previous input does not match the delivered action')
    idx=t[:,None]+torch.arange(19,300,20)
    valid=idx<len(item['desired'])
    idx=idx.clamp_max(len(item['desired'])-1)
    return dict(vision=item['vision'],sensors=sensors,valid=valid,
                target=torch.cat([item['desired'][idx]-sensors[:,None,-45:],item['trim'][idx]],dim=2))


def group_data(root,group,device='cuda'):
    def read(name):
        item=load_item(root,group[name])
        if 'latency' in group[name]:
            info=group[name]['latency']
            if not info['accepted'] or info['source']!=group[name]['sha256']:
                raise ValueError('Unverified student-side replay')
            motor=load_item(root,info)
            if set(motor)!={'sensors','desired','trim'}:
                raise ValueError('Invalid motor channels')
            # Keep cached noisy stereo features, replace only motor history and targets.
            item.update(motor)
        return knots(item)
    names=sorted(group)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(read,names))
    first=[]
    start=0
    for name,row in zip(names,rows,strict=True):
        n=group[name]['decisions']
        if len(row['vision'])!=n:
            raise ValueError('Incomplete training record')
        first.append(torch.full((n,),start,dtype=torch.long))
        start+=n
    batch={k:torch.cat([r[k] for r in rows]).to(device) for k in rows[0]}
    batch['history']=history_indices(torch.cat(first)).to(device)
    return batch


def correction_batch(rows,device='cuda'):
    data=[]
    for item in rows:
        x,y=example(item)
        idx=torch.arange(19,300,20)
        data.append(dict(**x,valid=y['valid'][idx],target=torch.cat([y['delta'][idx],y['trim'][idx]],dim=1)))
    if not data:
        raise ValueError('No verified corrections')
    return {k:torch.stack([row[k] for row in data]).to(device) for k in data[0]}


def objective(pred,truth,valid,scale):
    # The servo trim on the coarse grid is usually only a few microradians.
    # Do not let these 45 low-amplitude channels dominate movement learning.
    def term(idx):
        return loss(pred[:,:,idx],truth[:,:,idx],valid,scale[:,idx])
    return term(JOINTS)+.12*term([*range(14),15,16])+.08*term(slice(45,None))


@torch.no_grad()
def metrics(model,data,swap=False):
    model.eval()
    v=data['vision']
    if swap:
        v=v.roll(len(v)//2,0)
    z=torch.cat([model.tokens(v[i:i+512],data['sensors'][i:i+512]) for i in range(0,len(v),512)])
    pred=torch.cat([model.predict(z[idx]) for idx in data['history'].split(512)])
    y,valid=data['target'],data['valid']
    def mae(p,k):
        return float((p[:,k,JOINTS]-y[:,k,JOINTS]).abs()[valid[:,k]].mean()*1000)
    first=data['history'][:,0]==data['history'][:,-1]
    return dict(n=len(v),mae100=mae(pred,4),mae300=mae(pred,14),hold100=mae(torch.zeros_like(pred),4),
                trim100=float((pred[:,4,45:]-y[:,4,45:]).abs()[valid[:,4]].mean()*1000),
                first_arm100=float((pred[first,4,17:24]-y[first,4,17:24]).abs().mean()*1000),
                loss=float(objective(pred,y,valid,model.scale)))


def load_model(path,device='cuda'):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    if obj['schema']!='drive03':
        raise ValueError('Not a 45+45 drive checkpoint')
    model=Student(channels=90)
    model.load_state_dict(obj['student'])
    return model.eval().to(device)


def fit(root,manifest,dest,epochs,initial=None,added=()):
    torch.manual_seed(261217)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    start=time.monotonic()
    train,val=(group_data(root,manifest[k]) for k in ('train','val'))
    extra=None
    if initial is None:
        model=Student(channels=90).cuda()
        model.mean.copy_(train['sensors'].mean(0))
        model.std.copy_(train['sensors'].std(0).clamp_min(.002))
        scale=train['target'].square().mean(0).sqrt()
        scale[:,:45].clamp_(min=.0005)
        scale[:,45:].clamp_(min=.00001)
        model.scale.copy_(scale)
    else:
        model=load_model(initial)
        archive=[load_item(root,r) for r in manifest['corrections'].values()]
        if not added:
            raise ValueError('No on-policy data')
        extra=correction_batch([*archive,*added])
    loaded=time.monotonic()-start
    print('loaded',len(train['vision']),len(val['vision']),loaded,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=3.e-5 if initial else 5.e-4,weight_decay=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1.e-5)
    count=len(train['vision'])
    best=float('inf')
    log=[]
    for epoch in range(epochs):
        model.train()
        losses=[]
        order=torch.randperm((count+31)//32,device='cuda')
        for blocks in order.split(10):
            idx=(blocks[:,None]*32+torch.arange(32,device='cuda')).flatten()
            idx=idx[idx<count]
            unique,inverse=torch.unique(train['history'][idx],return_inverse=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=model.tokens(train['vision'][unique],train['sensors'][unique])
                pred=model.predict(z[inverse])
                total=objective(pred,train['target'][idx],train['valid'][idx],model.scale)
                if extra is not None:
                    j=torch.randint(len(extra['vision']),(12,),device='cuda')
                    out=model(extra['vision'][j],extra['sensors'][j])
                    total=total+.04*objective(out,extra['target'][j],extra['valid'][j],model.scale)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(total.detach())
        scheduler.step()
        row=metrics(model,val)
        row.update(epoch=epoch+1,train_loss=float(torch.stack(losses).mean()),elapsed=time.monotonic()-start)
        log.append(row)
        print(row,flush=True)
        if row['loss']<best:
            best=row['loss']
            torch.save(dict(schema='drive03',student=model.state_dict(),epoch=epoch+1),dest)
    model=load_model(dest)
    return dict(history=log,train_count=count,validation=metrics(model,val),swapped=metrics(model,val,True),
                corrections=0 if extra is None else len(extra['vision']),fresh=len(added),load_s=loaded,
                parameters=sum(p.numel() for p in model.parameters()))
