"""One autonomous policy, full-episode BC and free-base PPO with physical reset banks."""
from __future__ import annotations

import hashlib
import io
import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import warp as wp
from torch import nn

from coforobo.expert.cycle_env import CUTS, INPUT, SKILLS, Cycle, features
from coforobo.expert.v5 import FIXES
from coforobo.expert.v5_train import finish_update, log_prob

TASK = 'h2-free-cycle-amo36-v1'


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(INPUT))
        self.register_buffer('scale',torch.ones(INPUT))
        self.actor = nn.Sequential(nn.Linear(INPUT,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),
                                   nn.Linear(512,256),nn.SiLU(),nn.Linear(256,36))
        self.critic = nn.Sequential(nn.Linear(INPUT,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,1))
        self.log_std = nn.Parameter(torch.full((36,),-4.6))
        head = self.actor[-1]
        assert isinstance(head,nn.Linear)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    def forward(self,x):
        h = ((x-self.mean)/self.scale).clamp(-5,5)
        return self.actor(h),self.critic(h).squeeze(-1)


def load_bank(raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
        if json.loads(str(archive['provenance']))['sha256']!=FIXES or not json.loads(str(archive['diagnosis']))['physical']:
            raise ValueError('Unverified curriculum bank')
        seed = int(archive['seed'])
        if seed==17980086:
            raise ValueError('Reserved evaluation scene')
        data = {k:archive[k] for k in archive.files if k not in ('seed','diagnosis','provenance','stages')}
    tick = data['tick']
    if not (len(tick)>1 and tick[0]==0 and np.array_equal(np.diff(tick),np.resize([33,34,33],len(tick)-1))):
        raise ValueError('Unexpected curriculum timing')
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError('Nonfinite rollout start')
    # No unknown airborne particles or partial material time step at reset.
    eligible = (tick%100==0)&(data['air']>=0)&(data['air']<=20)
    if 'packets' not in data:
        eligible &= (data['air']==0)&np.isin(data['status'][:,2],[0,3500])
    bins = np.searchsorted(CUTS,tick,side='right')
    # A dose rollout starts at a real button-ready state before the latch.
    eligible_dose = (tick%100==0)&(tick>=14800)&(data['status'][:,2]==0)&(data['air']==0)
    indices = []
    for i,name in enumerate(SKILLS):
        ids = np.flatnonzero(eligible&(bins==i))
        if name=='dose':
            pouring = np.flatnonzero(eligible&(data['status'][:,2]>0)&(data['status'][:,2]<3500))
            ids = np.r_[np.flatnonzero(eligible_dose)[-2:],pouring]
        if not len(ids):
            raise ValueError('No valid reset for '+name)
        indices.append(ids)
    return seed,data,indices


class Bank:
    def __init__(self,env,data,indices,station=None):
        self.env = env
        self.data = {k:torch.as_tensor(a,device=env.dev,dtype=torch.float64 if k in
                    ('h','depth','rotation','vel','omega','last','lost','packets') else torch.float32) for k,a in data.items()}
        self.ids = [torch.as_tensor(a,device=env.dev) for a in indices]
        s = self.data
        # Supervised targets only. Reset and rollout use physical state, never these labels.
        goals = s.get('motor_goal',s['prev'])
        self.x = features(s['qpos'],s['qvel'],goals,s['touch'],s['loads'],s['coffee'],station or env.station,
                          env.pos,env.vel,env.sdk)[:-1]
        self.y = (goals[1:,env.amo]-goals[:-1,env.amo])/.1
        self.data.pop('motor_goal',None)
        if self.x.shape!=(len(self.y),INPUT) or not torch.isfinite(self.x).all():
            raise ValueError('Invalid BC data')

    def sample(self,parking):
        n = self.env.n
        if parking:
            rows = torch.zeros(n,device=self.env.dev,dtype=torch.long)
            strata = torch.zeros_like(rows)
        else:
            # Balanced physical starts in every update, including empty hands.
            strata = torch.arange(n,device=self.env.dev)%len(self.ids)
            rows = torch.zeros_like(strata)
            for i,ids in enumerate(self.ids):
                dst = rows[i::len(self.ids)]
                dst.copy_(ids[torch.randint(len(ids),dst.shape,device=ids.device)])
        return {k:v[rows] for k,v in self.data.items()},strata


def imitation(net,bank,n):
    ids = torch.randint(len(bank.x),(n,),device=bank.x.device)
    mu,_ = net(bank.x[ids])
    # Archived drive positions are not AMO base commands. No labels for slots 28:36.
    return (mu[:,:28]-bank.y[ids]).square().mean()


def clone(net,bank,updates):
    net.mean.copy_(bank.x.mean(0))
    net.scale.copy_(bank.x.std(0).clamp_min(.02))
    opt = torch.optim.AdamW(net.actor.parameters(),lr=5e-4,fused=True)
    for _ in range(updates):
        loss = imitation(net,bank,512)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.actor.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        return (net(bank.x)[0][:,:28]-bank.y).square().mean().item()


@torch.no_grad()
def rollout(env,bank,net,steps,parking,noise,explore=True):
    s,strata = bank.sample(parking)
    x = env.reset(s,noise,parking)
    total = x.new_zeros(env.n)
    rows = []
    seen = x.new_zeros(env.n,7,dtype=torch.bool)
    for i in range(steps):
        mu,value = net(x)
        a = mu+net.log_std.exp()*torch.randn_like(mu) if explore else mu
        lp = log_prob(mu,net.log_std,a)
        valid = ~env.bad
        nxt,r,done = env.step(a)
        total += r
        if explore:
            rows.append((x,a,lp,value,r,done,valid))
        loads = env.contacts.loads
        seen |= torch.stack((loads[:,:3].amin(1)>.5,env.status[:,0]>0,loads[:,3:5].sum(1)>.25,
                             env.status[:,2]>0,env.status[:,4]>0,env.bed.bound,env.peak>50),1)&valid[:,None]
        x = nxt
        if i%6==5 and done.all().item():
            break
    env.check()
    if not total.isfinite().all() or not x.isfinite().all():
        raise FloatingPointError('Nonfinite training data')
    metrics = dict(steps=i+1,parking=parking,return_mean=total.mean().item(),survivors=int((~done).sum()),
                   observed=dict(zip(('grip','picked','fork','dose','returned','bound','press50'),seen.sum(0).tolist(),strict=True)),
                   certified=False)
    if not explore:
        return None,metrics
    obs,action,old,value,reward,terminal,valid = (torch.stack(part) for part in zip(*rows,strict=True))
    metrics['transitions'] = int(valid.sum())
    metrics['surviving_by_start'] = dict(zip(SKILLS,torch.bincount(strata,weights=(~done).float(),
                                                        minlength=len(SKILLS)).tolist(),strict=True))
    metrics['by_start'] = dict(zip(SKILLS,torch.bincount(strata,weights=valid.sum(0).float(),
                                                       minlength=len(SKILLS)).tolist(),strict=True))
    following = net(x)[1]
    carry = torch.zeros_like(following)
    adv = torch.empty_like(reward)
    for t in reversed(range(len(rows))):
        carry = reward[t]-value[t]+.999*(~terminal[t])*(following+.95*carry)
        adv[t] = carry
        following = value[t]
    return (obs[valid],action[valid],old[valid],(value+adv)[valid],adv[valid]),metrics


def learn(batch,bank,net,opt):
    x,a,old,returns,adv = batch
    if len(adv)<2:
        raise RuntimeError('No valid transitions')
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    last_kl = 0.
    for _ in range(4):
        kls = []
        for ix in torch.randperm(len(x),device=x.device).split(4096):
            mu,v = net(x[ix])
            logratio = log_prob(mu,net.log_std,a[ix])-old[ix]
            ratio = logratio.exp()
            obj = torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            kl = ((ratio-1)-logratio).mean()
            kls.append(kl.detach())
            loss = -obj.mean()+.5*(v-returns[ix]).square().mean()+25*imitation(net,bank,512)-.001*net.log_std.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        last_kl = torch.stack(kls).mean().item()
        if not np.isfinite(last_kl):
            raise FloatingPointError('Nonfinite KL')
        if last_kl>.012:
            break
    return last_kl


def train(raw,root: Path,commit,*,worlds=2048,seconds=2400,seed=4217,bc_updates=2500,max_updates=10000,
          horizon=30,resume=None,qualify=False,additional=()):
    start = time.monotonic()
    deadline = start+seconds
    if not 1<=seconds<=2400 or not len(SKILLS)<=worlds<=2048 or not 1<=horizon<=90:
        raise ValueError('Invalid budget')
    domain,data,indices = load_bank(raw)
    digest = hashlib.sha256(b''.join(hashlib.sha256(blob).digest() for blob in (raw,*additional))).hexdigest()
    folder = root/uuid.uuid4().hex
    folder.mkdir(parents=True,exist_ok=False)
    wp.init()
    stream = torch.cuda.Stream()
    torch.manual_seed(seed)
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):
        env = Cycle(worlds,domain)
        bank = Bank(env,data,indices)
        seeds = [domain]
        if additional:
            from coforobo.env.bare import BareStation
            from coforobo.expert.v5_scene import StationGeometry
            # Extra scenes supply supervised examples only; never restore a
            # contact state into a different station for RL.
            for blob in additional:
                key,values,bins = load_bank(blob)
                if ('motor_goal' in values)!=('motor_goal' in data):
                    raise ValueError('Mixed nominal and motor-aligned BC targets')
                if key in seeds or key==17980086:
                    raise ValueError('Repeated scene or evaluation leakage')
                seeds.append(key)
                model,_ = BareStation.draw(key).build()
                other = Bank(env,values,bins,StationGeometry(model,env.dev))
                bank.x = torch.cat((bank.x,other.x))
                bank.y = torch.cat((bank.y,other.y))
                del other
        net = Policy().cuda()
        opt = torch.optim.AdamW([{'params':net.actor.parameters(),'lr':1e-6},
                                 {'params':net.critic.parameters(),'lr':2e-4},
                                 {'params':[net.log_std],'lr':1e-5}],fused=True)
        begin = 0
        if resume is not None:
            saved = torch.load(resume,map_location='cpu',weights_only=True)
            if (saved['task'],saved['digest'],saved['runtime']['sha256'])!=(TASK,digest,FIXES):
                raise ValueError('Checkpoint mismatch')
            net.load_state_dict(saved['net'])
            opt.load_state_dict(saved['optimizer'])
            begin = saved['update']
            mse = saved['mse']
        else:
            mse = clone(net,bank,bc_updates)
        def save(update):
            tmp = folder/'latest.tmp'
            path = folder/f'update-{update:05}.pt'
            torch.save(dict(task=TASK,update=update,net=net.state_dict(),optimizer=opt.state_dict(),mse=mse,
                            digest=digest,runtime=env.runtime,domain=domain,worlds=worlds,seed=seed),tmp)
            tmp.replace(path)
            commit()
            print('CHECKPOINT',path,flush=True)
            return str(path)
        def log(row):
            row['seconds'] = round(time.monotonic()-start,2)
            with (folder/'metrics.jsonl').open('a') as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print('METRIC',json.dumps(row),flush=True)
        log(dict(task=TASK,domain=domain,bc_seeds=seeds,worlds=worlds,bc_mse=mse,bc_rows=len(bank.x),steps=horizon))
        last = save(begin)
        slowest = 0.
        training_end = deadline-(60 if qualify else 0)
        transitions = 0
        count = begin
        for i in range(begin+1,begin+max_updates+1):
            if finish_update(i-begin-1,max_updates,time.monotonic(),training_end,slowest):
                break
            tick = time.monotonic()
            torch.manual_seed(seed+i)
            parking = i%4==0
            # Uninterrupted on-policy trials from parking, interleaved with
            # all-skill resets. Stop early only when all lanes failed physically.
            length = 1800 if parking else horizon
            # No resetting to a later stage during an autonomous trial. Avoid
            # starting a long trial near the soft deadline.
            if parking and slowest and training_end-tick<max(90,slowest*2):
                break
            batch,metrics = rollout(env,bank,net,length,parking,min(1.,.25+.05*(i//4)))
            kl = learn(batch,bank,net,opt)
            transitions += metrics['transitions']
            count = i
            elapsed = time.monotonic()-tick
            slowest = max(slowest,elapsed)
            log(dict(update=i,kl=kl,iteration_s=elapsed,**metrics))
            if i%5==0:
                last = save(i)
        if count>begin and count%5:
            last = save(count)
        report = dict(task=TASK,checkpoint=last,worlds=worlds,updates=count-begin,transitions=transitions,
                      elapsed_s=time.monotonic()-start,certified=False)
        if qualify and count>begin and deadline-time.monotonic()>10:
            from coforobo.expert.cycle_audit import audit
            judge = audit(net,17980086,deadline)
            report.update(audit=judge,certified=judge['physical'],elapsed_s=time.monotonic()-start)
            log(dict(audit=judge))
        (folder/'result.json').write_text(json.dumps(report,indent=2))
        commit()
        return report
