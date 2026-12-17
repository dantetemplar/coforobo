"""Bounded reach profile. Separate steady-state PPO timing from CUPTI sampling."""
from __future__ import annotations

import time
from collections import Counter
from statistics import median

import torch

from coforobo.expert.v5 import ActorCritic, Reach, ticks
from coforobo.expert.v5_train import TASK, collect, update_policy


def kernels(env,net):
    with torch.no_grad():
        x = env.reset(1.)
        for i in range(3):
            x,_ = env.step(net(x)[0],ticks(i))
        env.check()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            x,_ = env.step(net(x)[0],ticks(0))
            torch.cuda.current_stream().synchronize()
        env.check()
    us = Counter()
    count = 0
    for e in prof.events():
        if e.device_type==torch.autograd.DeviceType.CUDA:
            us[e.name] += e.device_time_total
            count += 1
    total = sum(us.values())
    if not total:
        return {'available':False}
    groups = {g:100*sum(v for k,v in us.items() if token in k)/total for g,token in
              [('convex','ccd_kernel_builder'),('gjk','_gjk_kernel_builder'),
               ('epa','_epa_kernel_builder'),('broadphase','broadphase'),('gradient','_update_gradient'),
               ('skin','_deposit_'),('cholesky','_cholesky_')]}
    return dict(available=True,kernels=count,total_kernel_us=total,percent_nonexclusive=groups,
                top_us=[(k[:120],v) for k,v in us.most_common(12)])


def profile(worlds=128,steps=30,trace=False):
    import warp as wp
    if not 2<=worlds<=4096 or not 3<=steps<=120:
        raise ValueError('Outside profile bounds')
    start = time.monotonic()
    wp.init()
    torch.manual_seed(4217)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        net = ActorCritic().cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=5e-5,fused=True)
        env = Reach(worlds,4217)
        batch,_ = collect(env,net,3,True)
        update_policy(net,opt,batch)
        stream.synchronize()
        setup_s = time.monotonic()-start
        rows = []
        for i in range(3):
            torch.manual_seed(4217+i)
            before = time.monotonic()
            batch,_ = collect(env,net,steps,True)
            stream.synchronize()
            mid = time.monotonic()
            update_policy(net,opt,batch)
            stream.synchronize()
            end = time.monotonic()
            rows.append(dict(rollout_s=mid-before,learn_s=end-mid,total_s=end-before))
        stats = {k:median(r[k] for r in rows) for k in rows[0]}
        count = worlds*sum(ticks(i) for i in range(steps))
        stats.update(world_steps_s=count/stats['rollout_s'],ppo_decisions_s=steps*worlds/stats['total_s'])
        return dict(task=TASK,worlds=worlds,steps=steps,setup_s=setup_s,runtime=env.runtime,median=stats,
                    samples=rows,device_free_bytes=torch.cuda.mem_get_info()[0],
                    trace=kernels(env,net) if trace else None)
