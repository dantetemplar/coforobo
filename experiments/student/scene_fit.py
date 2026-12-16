"""Transformer 07. Initial image retention and corruption of own-command history."""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F

from coforobo.policy.scene_student import SCHEMAS, SceneStudent, load_scene
from coforobo.policy.visual_student import JOINTS
from experiments.student.drive_fit import group_data, objective


def starts(data):
    h = data['history']
    return torch.where(h[:,0]==h[:,-1])[0]


def split(data):
    ix = starts(data)
    if (torch.diff(ix,append=ix.new_tensor([len(data['history'])]))<=60).any():
        raise ValueError('Missing training label')
    vision = data['vision'][ix]
    # This is an auxiliary label only. At runtime the projection sees no joints.
    y = data['sensors'][ix+60,-45:][:,17:24]
    return vision,y


def ridge(x,y):
    x,y = x.double(),y.double()
    center = x.mean(0)
    x = x-center
    kernel = x @ x.T
    reg = kernel.diag().mean().clamp_min(1.e-12)*.1
    beta = torch.linalg.solve(kernel+reg*torch.eye(len(x),device=x.device),y-y.mean(0))
    return center.float(),(x.T @ beta).float(),y.mean(0).float()


@torch.no_grad()
def spatial(model,data):
    first,y = split(data)
    x = first[:,:,:768].flatten(1).float()
    model.posture_mean.copy_(y.mean(0))
    model.posture_std.copy_(y.std(0).clamp_min(.005))
    y = (y-model.posture_mean)/model.posture_std
    center,weight,_ = ridge(x,y)
    model.spatial_mean.copy_(center)
    model.spatial_weight.copy_(weight)
    # Never use the training image's own label to produce its input token.
    codes = []
    for i in range(len(x)):
        keep = torch.arange(len(x),device=x.device)!=i
        mean,w,b = ridge(x[keep],y[keep])
        codes.append((x[i]-mean) @ w+b)
    return torch.stack(codes).clamp(-4.,4.)


def owners(data):
    idx = starts(data)
    return torch.searchsorted(idx,torch.arange(len(data['history']),device=idx.device),right=True)-1


@torch.inference_mode()
def metrics(model,data,*,separate=False):
    model.eval()
    first,y = split(data)
    ix = starts(data)
    context = model.scene(first)
    n = len(ix)
    sensors = data['sensors']
    z = torch.cat([model.tokens(v,s) for v,s in zip(data['vision'].split(384),sensors.split(384),strict=True)])
    fused = model.auxiliary(first,sensors[ix])
    def rmse(x):
        return float(((x*model.posture_std+model.posture_mean-y)**2).mean().sqrt()*1000)
    length = int(torch.diff(ix,append=ix.new_tensor([len(sensors)] )).min())-3
    index = (ix[:,None]+torch.arange(length,device=ix.device)).flatten()
    h = data['history'][index]
    other = h.view(n,length,-1).roll(1,0).flatten(0,1)
    owners_by_frame = owners(data)
    mixed = None
    if model.mode=='direct':
        # Joint tokens cannot be spliced. Swap only the raw camera stream,
        # then re-encode each needed frame with its ORIGINAL motor query.
        mixed = torch.empty_like(z)
        for j in index.split(384):
            donor = ix[(owners_by_frame[j]-1)%n]+j-ix[owners_by_frame[j]]
            mixed[j] = model.tokens(data['vision'][donor],sensors[j])
    own = owners_by_frame[index]
    target = data['target'][index]
    def predict(swap_live,swap_first):
        parts = []
        for j in torch.arange(len(h),device=h.device).split(384):
            v = other[j] if swap_live else h[j]
            if mixed is not None:
                tokens = (mixed if swap_live else z)[h[j]]
            else:
                tokens = torch.cat([z[v,:48],z[h[j],48:]],dim=-1)
            scene = context[(own[j]-int(swap_first))%n]
            parts.append(model.decode(tokens,scene,sensors[h[j],-45:]))
        return torch.cat(parts)
    a,b = predict(False,False),predict(True,True)
    def mae(x,k=4):
        return float(x[:,k,JOINTS].abs().mean()*1000)
    result = dict(n=len(index),mae100=mae(a-target),mae300=mae(a-target,14),swapped=mae(b-target),
                  change=mae(b-a),fused_rmse=None if fused is None else rmse(fused),scene_rmse=rmse(context),
                  mean_rmse=rmse(torch.zeros_like(context)))
    if separate:
        for name,p in [('live',predict(True,False)),('first',predict(False,True))]:
            result[name+'_swapped'] = mae(p-target)
            result[name+'_change'] = mae(p-a)
        result['first_arm_mae'] = float((a-target)[::length,4,17:24].abs().mean()*1000)
        result['approach_mae'] = mae((a-target).reshape(n,length,15,90)[:,:60].flatten(0,1))
    return result


def fit(root,manifest,dest,epochs=36,*,flat=False,mode='stereopatch'):
    torch.manual_seed(261219)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    start = time.monotonic()
    train,val = (group_data(root,manifest[k]) for k in ('train','val'))
    model = SceneStudent(flat=flat,mode=mode).cuda()
    schema = SCHEMAS[model.mode]
    s = train['sensors']
    model.mean.copy_(s.mean(0))
    model.std.copy_(s.std(0).clamp_min(.002))
    scale = train['target'].square().mean(0).sqrt()
    scale[:,:45].clamp_(min=.0005)
    scale[:,45:].clamp_(min=.00001)
    model.scale.copy_(scale)
    code = spatial(model,train)
    own = owners(train)
    first,y = split(train)
    labels = (y-model.posture_mean)/model.posture_std
    ix = starts(train)
    opt = torch.optim.AdamW(model.parameters(),lr=5.e-4,weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1.e-5)
    count = len(s)
    best = float('inf')
    log = []
    print('loaded',count,len(val['vision']),time.monotonic()-start,flush=True)
    for epoch in range(epochs):
        model.train()
        losses = []
        for blocks in torch.randperm((count+31)//32,device='cuda').split(10):
            idx = (blocks[:,None]*32+torch.arange(32,device='cuda')).flatten()
            idx = idx[idx<count]
            unique,inverse = torch.unique(train['history'][idx],return_inverse=True)
            measured = s[unique].clone()
            # Local denoising BC, not physical correction labels. Perturb only
            # the previous action; preserve the original absolute target.
            jitter = torch.randn_like(measured[:,-45:])*.002
            jitter[:, :14] = 0.
            jitter *= (torch.rand(len(unique),1,device='cuda')<.45)
            measured[:,-45:] += jitter
            target = train['target'][idx].clone()
            target[:,:,:45] -= jitter[inverse[:,-1],None]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z = model.tokens(train['vision'][unique],measured)
                pred = model.decode(z[inverse],code[own[idx]],measured[inverse,-45:])
                aux = model.auxiliary(first,s[ix])
                total = objective(pred,target,train['valid'][idx],scale)
                if aux is not None:
                    total = total+.04*F.mse_loss(aux,labels)
            opt.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(total.detach())
        scheduler.step()
        if (epoch+1)%4==0 or epoch+1==epochs:
            row = metrics(model,val)
            row.update(epoch=epoch+1,loss=float(torch.stack(losses).mean()),elapsed=time.monotonic()-start)
            print(row,flush=True)
            log.append(row)
            if row['mae100']<best:
                best = row['mae100']
                torch.save(dict(schema=schema,student=model.state_dict(),epoch=epoch+1),dest)
    return dict(history=log,train_count=count,validation=metrics(load_scene(dest),val),
                parameters=sum(p.numel() for p in model.parameters()))
