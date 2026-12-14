"""Second PPO study: randomized wrist disturbances, 200 Hz decisions.

External pulses and episode boundaries belong to the trainer, not the policy.
Use the same eight training resets as PPO1 and no held-out episodes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_fast import VERSION,PERIOD,interpolate,observe
from experiments.bare.bare_residual import LIMIT,readings,load_motor
from experiments.bare.bare_ppo import Agent,batch,privileged,update
from experiments.bare.bare_ppo_env import Task,slice_reward
from experiments.bare.bare_ppo_reset import restore,frozen_query
from experiments.common.cell_teacher import save
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load
from experiments.bare.train_bare_ppo import write

SEED = 763005
POOL = {}


@torch.no_grad()
def sample(task,forecast,agent,force,on,duration,training):
    c = task.c
    restore(c,task.states[117])
    hand = c.model.body('left_hand_mount').id
    signals = task.inputs[117].copy()
    for key,v in task.loads[117].items():
        c.trace[key].append(v)
    truth = privileged(c)
    for key in task.loads[117]:
        c.trace[key].clear()
    goal = c.model.qpos0.copy()
    offset = np.zeros(len(LIMIT))
    error = None
    trajectory = []
    for block in np.split(forecast,300//PERIOD):
        first = len(c.trace['qpos'])
        x = observe(signals,block[0],offset)
        obs = torch.from_numpy(x)
        dist = agent.distribution(obs)
        a = dist.sample() if training else dist.mean
        value = agent.value(obs,torch.from_numpy(truth))
        try:
            command,offset = interpolate(block,offset,a.numpy().astype(float),c.model.actuator_ctrlrange,c.prev)
            for i,target in enumerate(command):
                c.data.xfrc_applied[hand,2] = force if on<=first+i<on+duration else 0.
                goal[c.pos] = target
                error = c.step(goal)
                if error:
                    break
                signals[:-1] = signals[1:]
                signals[-1] = readings(c.controller.history[-1][0])
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            error = str(exc)
        score = .25*slice_reward(c,first,False)-(6. if error else 0.)
        trajectory.append((x,truth,a.numpy(),dist.log_prob(a).sum().item(),value.item(),score))
        if error:
            break
        truth = privileged(c)
    n = len(c.trace['qpos'])
    fork = np.asarray(c.trace['fork_n'])
    held = bool(n==300 and not error and (np.asarray(c.trace['grip_n'])>.5).all() and (fork[-50:]>.25).all())
    return dict(seed=c.domain.seed,samples=n,force_N=force,on_ms=on,duration_ms=duration,
                held=held,failure=error,reward=sum(t[-1] for t in trajectory)),batch(trajectory)


def worker(root,index,weights,forecast,step):
    torch.set_num_threads(1)
    if index not in POOL:
        POOL[index] = Task(root,index)
    agent = Agent().eval()
    agent.load_state_dict(weights)
    torch.manual_seed(SEED+index+10*step)
    rng = np.random.default_rng([SEED,index,step])
    if step==0:
        probes = [(f,60,60) for f in (0.,-2.,-4.,-6.,-8.)]
    else:
        probes = [(float(rng.uniform(-6.,-2.)),int(rng.integers(30,121)),int(rng.integers(35,81))),
                  (float(rng.uniform(-4.,-1.)) if step%3 else 0.,int(rng.integers(30,121)),60)]
    return [sample(POOL[index],forecast,agent,*probe,training=bool(step)) for probe in probes]


def train(root,base,dest):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    plan = load(root/'fast/plan.json')
    original = load(root/'plan.json')
    if (plan['train']!=original['train'] or set(plan['held'])&set(original['held']+plan['train']) or
            plan['updates']!=plan['frozen_update'] or plan['period']!=PERIOD):
        raise ValueError('Different fast experiment')
    model,visual = base/'field5/actor.pt',base/'vision2/visual.npz'
    initial = root/'ppo1/motor024.pt'
    if plan['init']!=digest(initial):
        raise ValueError('Different initialization')
    agent = Agent()
    agent.actor.load_state_dict(load_motor(initial,model,visual).state_dict())
    with torch.no_grad():
        agent.log_std.fill_(-1.6)
    opt = torch.optim.Adam([dict(params=agent.actor.parameters(),lr=.00065),
                            dict(params=[agent.log_std],lr=.0004),dict(params=agent.critic.parameters(),lr=.003)],eps=1.e-5)
    dest.mkdir(exist_ok=False)
    m,_ = BareStation.draw(plan['train'][0]).build()
    field = Actor(model,visual,m.actuator_ctrlrange,gpu=True)
    inputs = []
    for i in range(len(plan['train'])):
        with np.load(root/f'anchor{i}/117.npz') as data:
            inputs.append({k:data[k] for k in ('history','estimate','confidence_mass','increment','rgb','sensors','previous')})
    paths = [Path(p) for p in (
             'experiments/bare/bare_ppo.py',
             'experiments/bare/bare_ppo_env.py',
             'experiments/bare/bare_ppo_reset.py',
             'experiments/bare/bare_residual.py',
             'experiments/bare/bare_fast.py',
             'experiments/bare/train_bare_fast.py',
             'experiments/stable/stable_actor.py',
             'experiments/common/bare.py',
             'experiments/common/cell.py',
             'experiments/common/controller.py',
             'experiments/ppo/ppo.py')]
    save(dest/'config.json',dict(scope='native randomized short fork tasks only',sampler_seed=SEED,
              period_ms=PERIOD,plan=digest(root/'fast/plan.json'),files={str(p):digest(p) for p in paths}))
    decisions = 0
    def snapshot(step):
        write(dest/f'state{step:03}.pt',dict(model=agent.state_dict(),optimizer=opt.state_dict(),update=step,
                                            decisions=decisions,rng=torch.get_rng_state()))
        write(dest/f'motor{step:03}.pt',dict(version=VERSION,motor=agent.actor.state_dict(),update=step,
                                            actor=plan['actor'],visual=plan['visual']))
    snapshot(0)
    with ExitStack() as stack:
        workers = [stack.enter_context(ProcessPoolExecutor(1,mp_context=get_context('spawn'))) for _ in range(4)]
        def collect(step):
            jobs = [workers[i%4].submit(worker,root,i,agent.state_dict(),frozen_query(field,data),step)
                    for i,data in enumerate(inputs)]
            return list(zip(*(pair for job in jobs for pair in job.result()),strict=True))
        before,_ = collect(0)
        save(dest/'initial.json',dict(records=before))
        for step in range(1,plan['updates']+1):
            if (dest/'STOP').exists() or (root/'STOP').exists():
                return
            rows,episodes = collect(step)
            stats = update(agent,opt,episodes,epochs=3)
            decisions += stats['transitions']
            stats.update(step=step,count=decisions,held=sum(r['held'] for r in rows))
            save(dest/f'update{step:03}.json',dict(**stats,records=rows))
            with (dest/f'batch{step:03}.npz').open('xb') as f:
                np.savez_compressed(f,lengths=[len(b['reward']) for b in episodes],
                                    **{k:np.concatenate([b[k] for b in episodes]) for k in episodes[0]})
            snapshot(step)
            print(step,stats['held'],decisions,stats['approximate_kl'],flush=True)
        after,_ = collect(0)
        save(dest/'training_comparison.json',dict(scope='training states only',before=before,after=after,
             decisions=decisions,final=digest(dest/f"motor{plan['updates']:03}.pt")))
        print('training cases',[sum(r['held'] for r in records) for records in (before,after)],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','dest'):
        p.add_argument(key,type=Path)
    train(**vars(p.parse_args()))
