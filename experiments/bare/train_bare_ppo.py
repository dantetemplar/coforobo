"""On-policy PPO on the current heel-free native H2. No BC fine-tuning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_ppo import Agent,update
from experiments.bare.bare_ppo_env import worker
from experiments.bare.bare_ppo_reset import frozen_query
from experiments.bare.bare_residual import VERSION,PERIOD,LIMIT,AXES
from experiments.common.cell_teacher import save
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load

SEED = 321805


def write(path,state):
    with path.open('xb') as f:
        torch.save(state,f)


def checkpoint(out,plan,agent,opt,step,count):
    write(out/f'state{step:03}.pt',dict(model=agent.state_dict(),optimizer=opt.state_dict(),update=step,
                                        decisions=count,rng=torch.get_rng_state()))
    write(out/f'motor{step:03}.pt',dict(version=VERSION,motor=agent.actor.state_dict(),update=step,
                                        actor=plan['actor'],visual=plan['visual']))


def train(root,base,out,workers=4):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    plan = load(root/'plan.json')
    actor,visual = base/'field5/actor.pt',base/'vision2/visual.npz'
    seeds = plan['train']
    if (len(set(seeds))!=8 or set(seeds)&set(plan['held']) or max(seeds)>=10**9 or
            digest(actor)!=plan['actor'] or digest(visual)!=plan['visual'] or
            plan['updates']!=plan['frozen_update'] or plan['updates']<=0):
        raise ValueError('Different model, scheduled evaluation or split')
    states = []
    receipts = []
    for i,seed in enumerate(seeds):
        folder = root/f'anchor{i}'
        meta = load(folder/'index.json')
        if seed!=meta['seed'] or not meta['rows']:
            raise ValueError('Missing pre-contact reset')
        resets = {}
        for row in meta['rows']:
            key = row['query']
            path = folder/f'{key}.npz'
            if digest(path)!=row['sha256'] or key in resets:
                raise ValueError('Changed initial state')
            with np.load(path) as data:
                # Frozen actor receives only its own causal memory and observation.
                resets[key] = {k:data[k] for k in ('history','estimate','confidence_mass','increment','rgb','sensors','previous')}
        states.append(resets)
        receipts.append(digest(folder/'index.json'))
    out.mkdir(exist_ok=False)
    model,_ = BareStation.draw(seeds[0]).build()
    field = Actor(actor,visual,model.actuator_ctrlrange,gpu=True)
    agent = Agent()
    opt = torch.optim.Adam([dict(params=agent.actor.parameters(),lr=.00065),
                            dict(params=[agent.log_std],lr=.0004),dict(params=agent.critic.parameters(),lr=.003)],eps=1.e-5)
    paths = [Path(p) for p in (
             'experiments/bare/bare_ppo.py',
             'experiments/bare/bare_ppo_env.py',
             'experiments/bare/bare_ppo_reset.py',
             'experiments/bare/bare_residual.py',
             'experiments/bare/train_bare_ppo.py',
             'experiments/stable/stable_actor.py',
             'experiments/common/bare.py',
             'experiments/common/cell.py',
             'experiments/common/controller.py',
             'experiments/ppo/ppo.py')]
    save(out/'config.json',dict(scope='native training tasks: one BC query, closed-loop residual, no cycle credit',
                                sampler_seed=SEED,plan=digest(root/'plan.json'),indices=receipts,
                                files={str(p):digest(p) for p in paths},mujoco=mj.__version__,torch=str(torch.__version__),
                                period_ms=PERIOD,axes=AXES.tolist(),limits_rad=LIMIT.tolist(),workers=workers))
    checkpoint(out,plan,agent,opt,0,0)
    decisions = 0
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(1,mp_context=get_context('spawn'))) for _ in range(workers)]
        def collect(step,mode):
            futures = []
            for i,resets in enumerate(states):
                available = sorted(resets)
                if mode=='train':
                    # Cycle uniformly through the training resets, never select
                    # by outcome. Each sample has an independent action stream.
                    available = [available[(2*step+i+j)%len(available)] for j in range(2)]
                forecasts = [frozen_query(field,resets[k]) for k in available]
                futures.append(pools[i%workers].submit(worker,root,i,agent.state_dict(),available,
                                                       forecasts,SEED+step*100+i,mode))
            return [value for job in futures for value in job.result()]

        before = [r for r,_ in collect(0,'zero')]
        save(out/'zero.json',dict(exact=True,records=before))
        print('zero parity',len(before),sum(r['samples'] for r in before),flush=True)
        for step in range(1,plan['updates']+1):
            if (out/'STOP').exists() or (root/'STOP').exists():
                print('Stopped between updates',flush=True)
                return
            start = time.monotonic()
            rows,batches = zip(*collect(step,'train'),strict=True)
            stats = update(agent,opt,batches)
            decisions += stats['transitions']
            stats.update(step=step,count=decisions,seconds=round(time.monotonic()-start,2),
                         failed=sum(r['failure'] is not None for r in rows))
            save(out/f'update{step:03}.json',dict(**stats,records=rows))
            with (out/f'batch{step:03}.npz').open('xb') as f:
                np.savez_compressed(f,lengths=[len(b['reward']) for b in batches],
                                    **{k:np.concatenate([b[k] for b in batches]) for k in batches[0]})
            checkpoint(out,plan,agent,opt,step,decisions)
            print(stats,flush=True)
        after = [r for r,_ in collect(plan['updates'],'evaluation')]
        save(out/'training_comparison.json',dict(scope='training states only',before=before,after=after,
             decisions=decisions,final=digest(out/f"motor{plan['updates']:03}.pt")))
        print('training cases',[(sum(r['failure'] is None for r in rows),np.mean([r['reward'] for r in rows]))
                                for rows in (before,after)],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','base','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--workers',type=int,choices=range(1,9),default=4)
    train(**vars(p.parse_args()))
