"""Verify measured Warp rewards and all updates for the empty fork pilot only."""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_ppo import Agent,reward,update
from experiments.bare.bare_residual import PERIOD
from experiments.common.cell_teacher import save
from experiments.ppo.ppo import gae
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load


def verify(root,base,folder):
    info = load(folder/'config.json')
    plan = load(root/'plan.json')
    initial = root/'ppo1/motor024.pt'
    if (info['seed'] not in plan['train'] or info['initial']!=digest(initial) or
            info['reset']!=digest(root/f"anchor{plan['train'].index(info['seed'])}/117.npz")):
        raise ValueError('Different Warp calibration')
    torch.set_num_threads(1)
    torch.manual_seed(50451)
    # Recreate the same weight initialization order, including field5.
    m,_ = BareStation.draw(info['seed']).build()
    Actor(base/'field5/actor.pt',base/'vision2/visual.npz',m.actuator_ctrlrange,gpu=False)
    agent = Agent()
    agent.actor.load_state_dict(torch.load(initial,weights_only=True,map_location='cpu')['motor'])
    opt = torch.optim.Adam([dict(params=agent.actor.parameters(),lr=.00025),
              dict(params=[agent.log_std],lr=.00025),dict(params=agent.critic.parameters(),lr=.002)])
    rows = []
    decisions = 0
    for i in range(info['updates']+2):
        path = folder/f'physical{i}.npz'
        stats = load(folder/f'iteration{i}.json')
        if stats['training']!=(0<i<=info['updates']):
            raise ValueError('Inconsistent episode type')
        with np.load(path) as log:
            data = dict(log)
        q,g,p,angles,lengths = [data.pop(k) for k in ('qpos','grip','pads','tilt','lengths')]
        if q.shape!=(300,info['worlds'],67) or not np.isfinite(q).all() or len(lengths)!=info['worlds']:
            raise ValueError('Different pilot horizon')
        np.testing.assert_allclose(angles,np.degrees(np.arccos((1.-2.*np.square(q[:,:,57:59]).sum(2)).clip(-1.,1.))),atol=1.e-6)
        begin = 0
        for j,(r,length) in enumerate(zip(stats['rows'],lengths,strict=True)):
            if r['world']!=j or r['steps']!=300 or length*PERIOD!=300 or r['failure']:
                raise ValueError('Incomplete training pilot')
            end = begin+int(length)
            rewards = []
            for k in range(0,300,PERIOD):
                sl = slice(k,k+PERIOD)
                rewards.append(reward(g[sl,j],p[sl,j],np.zeros(PERIOD),angles[sl,j],False))
            np.testing.assert_array_equal(np.array(rewards,'f'),data['reward'][begin:end])
            adv = gae(data['reward'][begin:end],data['old_value'][begin:end],gamma=.985,lam=.94)
            np.testing.assert_array_equal(adv,data['advantage'][begin:end])
            np.testing.assert_array_equal(adv+data['old_value'][begin:end],data['returns'][begin:end])
            np.testing.assert_allclose(sum(rewards),r['reward'],atol=1.e-7)
            begin = end
        # Advance the sampler by the same number of draws, verifying the
        # recorded unbounded Gaussian actions before applying PPO.
        with torch.no_grad():
            for j in range(300//PERIOD):
                ids = np.arange(j,begin,300//PERIOD)
                dist = agent.distribution(torch.from_numpy(data['obs'][ids]))
                latent = dist.sample() if stats['training'] else dist.mean
                torch.testing.assert_close(latent,torch.from_numpy(data['latent'][ids]),rtol=0.,atol=0.)
        if stats['training']:
            actual = update(agent,opt,[data],epochs=3)
            if actual!=stats['stats']:
                raise ValueError('Different Warp update')
            decisions += actual['transitions']
            export = torch.load(folder/f'motor{i}.pt',map_location='cpu',weights_only=True)
            torch.testing.assert_close(export['motor'],agent.actor.state_dict(),rtol=0.,atol=0.)
        rows.append(dict(training=stats['training'],trace=digest(path),min_grip=float(g.min()),
                         last_fork_N=p[-1].sum(1).tolist(),mean_reward=float(np.mean([r['reward'] for r in stats['rows']]))))
    return dict(scope='Warp CPU reward and optimizer replay only, not a full cycle',
                decisions=decisions,exact_updates=info['updates'],config=digest(folder/'config.json'),rows=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','folder','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.base,args.folder)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Changed pilot verification')
    else:
        save(args.dest,result)
    print(result['decisions'],result['exact_updates'])
