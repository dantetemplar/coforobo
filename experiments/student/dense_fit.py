"""BC on separate sensory tokens. Cache indices are never model inputs."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import torch

from coforobo.policy.consolidation import history_weights
from coforobo.policy.dense_student import (
    ARCHIVE_SCHEMA,
    SCHEMA,
    STREAM_SCHEMA,
    ArchiveStudent,
    DenseStudent,
    StreamingStudent,
    load_dense,
)
from coforobo.policy.visual_student import JOINTS
from experiments.student.dense_data import FRAMES
from experiments.student.drive_fit import load_item, objective
from experiments.student.fit import history_indices


def data_from_cache(root,records,device='cuda'):
    def read(name):
        row = records[name]
        if row['name']!=name or row['path']!=name+'.pt':
            raise ValueError('Mislabeled feature record')
        item = load_item(root,row)
        shapes = dict(vision=(FRAMES,192,817),sensors=(FRAMES,2255),target=(FRAMES,15,90),valid=(FRAMES,15))
        if set(item)!=set(shapes) or any(tuple(item[k].shape)!=shape for k,shape in shapes.items()):
            raise ValueError('Invalid native token data')
        if not item['valid'].all() or not all(torch.isfinite(t).all() for t in item.values()):
            raise ValueError('Missing labels or nonfinite observations')
        return item
    with ThreadPoolExecutor(max_workers=4) as pool:
        items = list(pool.map(read,sorted(records)))
    n = len(items)*FRAMES
    batch = {key:torch.cat([row[key] for row in items]).to(device) for key in items[0]}
    batch['history'] = history_indices((torch.arange(n)//FRAMES)*FRAMES).to(device)
    return batch


@torch.inference_mode()
def metrics(model,data,*,ablate=False):
    model.eval()
    goal = data['target']
    if isinstance(model,ArchiveStudent):
        v = data['vision']
        parts,axis = [384,433],-1
        def predict(images):
            outputs = [model.sequence(x[None],s[None])[0] for x,s in
                       zip(images.split(FRAMES),data['sensors'].split(FRAMES),strict=True)]
            return torch.cat(outputs)
    else:
        v = torch.cat([model.image_tokens(x) for x in data['vision'].split(128)])
        s = model.motor_tokens(data['sensors'])
        parts,axis = [192,192],1
        def predict(images):
            return torch.cat([model.decode(images[i],s[i]) for i in data['history'].split(64)])
    out = predict(v)
    def mae(err,k=4):
        return float(err[:,k,JOINTS].abs().mean()*1000)
    err = out-goal
    result = dict(n=len(goal),mae100=mae(err),mae300=mae(err,14),hold100=mae(goal),
                  first_arm_mae=float(err[::FRAMES,4,17:24].abs().mean()*1000))
    if ablate:
        # Equal length and one episode per seed. Roll by one entire scene;
        # never replace sensor readings or the comparisons' target commands.
        other = v.roll(FRAMES,0)
        rgb,depth = v.split(parts,dim=axis)
        for name,val in [('rgb',torch.cat([rgb.roll(FRAMES,0),depth],axis)),
                         ('depth',torch.cat([rgb,depth.roll(FRAMES,0)],axis)),('both',other)]:
            p = predict(val)
            result[name+'_mae100'] = mae(p-goal)
            result[name+'_change'] = mae(p-out)
    return result


def fit(root,records,path,epochs=36,*,streaming=False,archive=False):
    torch.manual_seed(261219)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    start = time.monotonic()
    train,val = (data_from_cache(root,records[k]) for k in ('train','val'))
    if archive and streaming:
        raise ValueError('Choose either 09 or 10')
    model = (ArchiveStudent() if archive else StreamingStudent() if streaming else DenseStudent()).cuda()
    schema = ARCHIVE_SCHEMA if archive else STREAM_SCHEMA if streaming else SCHEMA
    s = train['sensors']
    model.mean.copy_(s.mean(0))
    model.std.copy_(s.std(0).clamp_min(.002))
    scale = train['target'].square().mean(0).sqrt()
    scale[:,:45].clamp_(min=.0005)
    scale[:,45:].clamp_(min=.00001)
    model.scale.copy_(scale)
    optimizer = torch.optim.AdamW(model.parameters(),lr=4.e-4,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=1.e-5)
    best = float('inf')
    log = []
    count = len(s)
    # Never sample an archive with a truncated or cross-episode prefix.
    plans = history_weights(s.unflatten(0,(-1,FRAMES))) if archive else None
    block = FRAMES if archive else 16
    print('loaded',count,len(val['sensors']),torch.cuda.get_device_name(),time.monotonic()-start,flush=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        for blocks in torch.randperm(count//block,device='cuda').split(1 if archive else 8):
            idx = (blocks[:,None]*block+torch.arange(block,device='cuda')).flatten()
            if archive:
                unique,inverse = idx,None
            else:
                unique,inverse = torch.unique(train['history'][idx],return_inverse=True)
            measured = s[unique].clone()
            # Preserve the absolute action label when corrupting the last action.
            jitter = torch.randn_like(measured[:,-45:])*.002
            jitter[:,:14] = 0.
            jitter *= torch.rand(len(unique),1,device='cuda')<.45
            measured[:,-45:] += jitter
            target = train['target'][idx].clone()
            noise = jitter if inverse is None else jitter[inverse[:,-1]]
            target[:,:,:45] -= noise[:,None]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if isinstance(model,ArchiveStudent):
                    assert plans is not None
                    pred = model.sequence(train['vision'][idx][None],measured[None],plans[blocks])[0]
                else:
                    assert inverse is not None
                    images = model.image_tokens(train['vision'][unique])
                    motors = model.motor_tokens(measured)
                    pred = model.decode(images[inverse],motors[inverse])
                total = objective(pred,target,train['valid'][idx],scale)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(total.detach())
        schedule.step()
        if (epoch+1)%4==0 or epoch+1==epochs:
            row = metrics(model,val)
            row.update(epoch=epoch+1,loss=float(torch.stack(losses).mean()),elapsed=time.monotonic()-start)
            print(row,flush=True)
            log.append(row)
            if row['mae100']<best:
                best = row['mae100']
                torch.save(dict(schema=schema,student=model.state_dict(),epoch=epoch+1),path)
    return dict(schema=schema,history=log,train_count=count,validation=metrics(load_dense(path),val,ablate=True),
                parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name())
