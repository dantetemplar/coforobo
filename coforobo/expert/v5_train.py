"""Bounded BC and on-policy reach jobs. No host transitions in the simulator loop."""
from __future__ import annotations

import hashlib
import io
import re
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.v5 import FIXES, OBS, ActorCritic, Reach, ticks, verify_runtime

TASK = 'h2-fixed-reach-v2'


def save(root,net,optimizer,stage,update,metadata,commit):
    name = f'{stage}-{uuid.uuid4().hex}.pt'
    path = root/name
    tmp = path.with_suffix('.tmp')
    torch.save(dict(task=TASK,fixes=FIXES,model=net.state_dict(),optimizer=optimizer.state_dict(),
                    stage=stage,update=update,metadata=metadata),tmp)
    tmp.replace(path)
    commit()
    return name


def load(root,checkpoint,net,optimizer):
    if not re.fullmatch(r'(bc|ppo)-[0-9a-f]{32}\.pt',checkpoint):
        raise ValueError('Expected a Teacher v5 checkpoint ID')
    data = torch.load(root/checkpoint,weights_only=True,map_location='cpu')
    if data['task']!=TASK or data['fixes']!=FIXES:
        raise ValueError('Teacher task or Warp provenance mismatch')
    net.load_state_dict(data['model'])
    if data['stage']=='ppo':
        optimizer.load_state_dict(data['optimizer'])
        return data['update']
    return 0


def clone(samples: bytes,updates: int,seed: int,root: Path,commit):
    if not 1<=updates<=5000 or len(samples)>32*1024**2:
        raise ValueError('Invalid BC budget')
    runtime = verify_runtime()
    torch.manual_seed(seed)
    with np.load(io.BytesIO(samples),allow_pickle=False) as data:
        x,y = (torch.as_tensor(data[k],device='cuda',dtype=torch.float32) for k in ('obs','actions'))
        seeds = np.unique(data['seed']).tolist()
    if (x.shape!=(len(x),OBS) or not len(x) or y.shape!=(len(x),28) or
            not torch.isfinite(x).all() or not torch.isfinite(y).all()):
        raise ValueError('Invalid reach samples')
    net = ActorCritic().cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=3e-4,fused=True)
    def error():
        with torch.no_grad():
            return (net(x)[0][:,:28]-y).square().mean().item()
    before = error()
    for _ in range(updates):
        idx = torch.randint(len(x),(512,),device='cuda')
        loss = (net(x[idx])[0][:,:28]-y[idx]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
    after = error()
    if not np.isfinite(after):
        raise FloatingPointError('Nonfinite BC loss')
    info = dict(runtime=runtime,samples_sha256=hashlib.sha256(samples).hexdigest(),train_seeds=seeds,
                task=TASK,seed=seed,rows=len(x),mse_before=before,mse_after=after)
    return dict(info,checkpoint=save(root,net,optimizer,'bc',updates,info,commit))


def log_prob(mu,log_std,action):
    # The constant cancels in the likelihood ratio. Use the unclipped sample.
    return (-.5*((action-mu)*(-log_std).exp()).square()-log_std).sum(-1)


def advantages(rewards,values,bootstrap):
    # Synchronous time limits, not terminal successes. Never cross a reset.
    out = torch.empty_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for t in reversed(range(len(rewards))):
        carry = rewards[t]+.999*bootstrap-values[t]+(.999*.95)*carry
        out[t] = carry
        bootstrap = values[t]
    return out


def update_policy(net,optimizer,batch):
    obs,action,old,value,reward,bootstrap = batch
    adv = advantages(reward,value,bootstrap)
    returns = (value+adv).flatten()
    adv = (adv.flatten()-adv.mean())/(adv.std()+1e-8)
    obs,action,old = obs.flatten(0,1),action.flatten(0,1),old.flatten()
    losses = []
    for _ in range(4):
        for ids in torch.randperm(len(obs),device=obs.device).split(4096):
            mu,v = net(obs[ids])
            lp = log_prob(mu[:,:28],net.log_std,action[ids])
            ratio = (lp-old[ids]).exp()
            obj = torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids])
            loss = -obj.mean()+.5*(v-returns[ids]).square().mean()-.001*net.log_std.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            losses.append(loss.detach())
    if not torch.isfinite(torch.stack(losses)).all() or not torch.stack(
            [p.detach().isfinite().all() for p in net.parameters()]).all():
        raise FloatingPointError('Nonfinite PPO update')
    return torch.stack(losses).mean().item()


@torch.no_grad()
def collect(env,net,steps,explore):
    x = env.reset(1.)
    start = env.distance.clone()
    obs,actions,old,value,reward = [x.new_empty(steps,len(x),*shape) for shape in ((OBS,),(28,),(),(),())]
    for t in range(steps):
        mu,v = net(x)
        a = mu[:,:28]
        if explore:
            a = a+net.log_std.exp()*torch.randn_like(a)
        obs[t],actions[t],value[t] = x,a,v
        old[t] = log_prob(mu[:,:28],net.log_std,a)
        x,reward[t] = env.step(a,ticks(t))
    bootstrap = net(x)[1]
    env.check()
    if not torch.isfinite(reward).all() or not torch.isfinite(x).all():
        raise FloatingPointError('Nonfinite reach rollout')
    return (obs,actions,old,value,reward,bootstrap),start


def finish_update(completed,requested,now,deadline,slowest):
    """Stop only at an update boundary. Leave time to commit the final checkpoint."""
    return completed>=requested or (deadline is not None and now+1.25*slowest+5>=deadline)


def run(action,worlds,steps,updates,seed,root=None,checkpoint='',commit=None,*,deadline=None):
    import warp as wp
    limit = 4096 if 'collision_core' in FIXES else 512
    if (not 2<=worlds<=limit or not 3<=steps<=240 or not 1<=updates<=100 or
            action not in ('benchmark','ppo','evaluate') or (action!='ppo' and updates!=1)):
        raise ValueError('Invalid reach job or budget')
    if action!='benchmark' and (not checkpoint or root is None):
        raise ValueError('BC/PPO checkpoint required')
    if action=='ppo' and commit is None:
        raise ValueError('Checkpoint storage required')
    before = time.monotonic()
    wp.init()
    torch.manual_seed(seed)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        net = ActorCritic().cuda()
        optimizer = torch.optim.AdamW(net.parameters(),lr=5e-5,fused=True)
        offset = load(root,checkpoint,net,optimizer) if checkpoint else 0
        env = Reach(worlds,seed)
        collect(env,net,3,False)
        stream.synchronize()
        ready = time.monotonic()
        results = []
        count = worlds*sum(ticks(i) for i in range(steps))
        slowest = 0.
        for i in range(updates):
            torch.manual_seed(seed if action=='evaluate' else seed+offset+i)
            start = time.monotonic()
            batch,initial = collect(env,net,steps,action=='ppo')
            stream.synchronize()
            elapsed = time.monotonic()-start
            metrics = dict(update=offset+i+1,world_steps_s=count/elapsed,decisions_s=steps*worlds/elapsed,
                           initial_gap_m=initial.mean().item(),final_gap_m=env.distance.mean().item(),
                           return_mean=batch[4].sum(0).mean().item())
            if action=='ppo':
                metrics['loss'] = update_policy(net,optimizer,batch)
            metrics['iteration_s'] = time.monotonic()-start
            results.append(metrics)
            slowest = max(slowest,metrics['iteration_s'])
            final = finish_update(i+1,updates,time.monotonic(),deadline,slowest)
            if action=='ppo' and ((i+1)%5==0 or final):
                info = dict(runtime=env.runtime,seed=seed,worlds=worlds,steps=steps,parent=checkpoint,metrics=metrics.copy())
                metrics['checkpoint'] = save(root,net,optimizer,'ppo',offset+i+1,info,commit)
                print(metrics,flush=True)
            if final:
                break
        return dict(task=TASK,action=action,runtime=env.runtime,worlds=worlds,steps=steps,setup_s=ready-before,
                    world_ticks=count*len(results),wall_s=time.monotonic()-before,results=results,
                    stop_reason='time_budget' if len(results)<updates else 'updates',
                    peak_torch_bytes=torch.cuda.max_memory_allocated())
