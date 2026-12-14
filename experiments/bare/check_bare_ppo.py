"""Reconstruct all PPO updates on CPU from the saved rollouts, no simulation."""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.bare.bare_ppo import Agent,update
from experiments.bare.bare_residual import VERSION
from experiments.common.cell_teacher import save
from experiments.ppo.ppo import gae
from experiments.common.stable_review import load


def verify(root,experiment):
    torch.set_num_threads(1)
    plan,config = load(root/'plan.json'),load(experiment/'config.json')
    if config['plan']!=digest(root/'plan.json') or any(digest(Path(k))!=v for k,v in config['files'].items()):
        raise ValueError('Different plan or code')
    period = config['period_ms']
    comparison = load(experiment/'training_comparison.json')
    if period==20:
        version = VERSION
        zero = load(experiment/'zero.json')
        if not zero['exact'] or zero['records']!=comparison['before']:
            raise ValueError('Different parity record')
    elif period==5:
        from experiments.bare.bare_fast import VERSION as version
        if load(experiment/'initial.json')['records']!=comparison['before'] or plan['period']!=period:
            raise ValueError('Different initial training set')
    else:
        raise ValueError('Unknown sampling rate')
    agent = Agent()
    opt = torch.optim.Adam([dict(params=agent.actor.parameters()),dict(params=[agent.log_std]),
                            dict(params=agent.critic.parameters())])
    def state(i):
        return torch.load(experiment/f'state{i:03}.pt',map_location='cpu',weights_only=True)
    previous = state(0)
    agent.load_state_dict(previous['model'])
    opt.load_state_dict(previous['optimizer'])
    if period==20:
        if agent.actor.net[-1].weight.count_nonzero() or agent.actor.net[-1].bias.count_nonzero():
            raise ValueError('Nonzero initial readout')
    else:
        parent = root.parent/'ppo1/motor024.pt'
        if digest(parent)!=plan['init']:
            raise ValueError('Changed native parent')
        torch.testing.assert_close(agent.actor.state_dict(),torch.load(parent,weights_only=True)['motor'],rtol=0.,atol=0.)
    initial = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach().clone()
    count = branches = steps = 0
    rows = []
    for i in range(1,plan['updates']+1):
        file = experiment/f'batch{i:03}.npz'
        stats = load(experiment/f'update{i:03}.json')
        with np.load(file) as saved:
            data = dict(saved)
        lengths = data.pop('lengths')
        if lengths.sum()!=len(data['obs']) or min(lengths)<1:
            raise ValueError('Missing episode boundaries')
        begin = 0
        for length,record in zip(lengths,stats['records'],strict=True):
            end = begin+int(length)
            if record['seed'] not in plan['train'] or record['seed'] in plan['held']:
                raise ValueError('Held-out scene in training')
            steps += record['samples']
            if record['samples']>length*period or record['samples']<(length-1)*period:
                raise ValueError('Inconsistent decision period')
            reward = data['reward'][begin:end]
            np.testing.assert_allclose(reward.sum(),record['reward'],atol=5.e-6,rtol=0.)
            adv = gae(reward,data['old_value'][begin:end],gamma=.985,lam=.94)
            np.testing.assert_array_equal(adv,data['advantage'][begin:end])
            np.testing.assert_array_equal(adv+data['old_value'][begin:end],data['returns'][begin:end])
            begin = end
        branches += len(lengths)
        torch.set_rng_state(previous['rng'])
        recalc = update(agent,opt,[data],epochs=5 if period==20 else 3)
        if any(stats[k]!=v for k,v in recalc.items()):
            raise ValueError('Changed losses or likelihood ratio')
        count += recalc['transitions']
        checkpoint = state(i)
        if checkpoint['update']!=i or checkpoint['decisions']!=count:
            raise ValueError('Different update or sample count')
        torch.testing.assert_close(agent.state_dict(),checkpoint['model'],rtol=0.,atol=0.)
        torch.testing.assert_close(torch.get_rng_state(),checkpoint['rng'],rtol=0.,atol=0.)
        motor = experiment/f'motor{i:03}.pt'
        exported = torch.load(motor,map_location='cpu',weights_only=True)
        if (set(exported)!={'version','actor','visual','update','motor'} or exported['version']!=version
                or exported['update']!=i or any(exported[k]!=plan[k] for k in ('actor','visual'))):
            raise ValueError('Non-deployable policy')
        torch.testing.assert_close(agent.actor.state_dict(),exported['motor'],rtol=0.,atol=0.)
        rows.append(dict(step=i,batch=digest(file),actor=digest(motor),**recalc))
        previous = checkpoint
    diff = torch.nn.utils.parameters_to_vector(agent.actor.parameters()).detach()-initial
    if not diff.count_nonzero() or count!=comparison['decisions'] or comparison['final']!=rows[-1]['actor']:
        raise ValueError('Missing policy change')
    return dict(plan=digest(root/'plan.json'),decisions=count,episodes=branches,steps=steps,
                changed_parameters=int(diff.count_nonzero()),delta_l2=float(diff.norm()),
                exact_updates=len(rows),minibatches=sum(r['minibatches'] for r in rows),records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','experiment','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = verify(args.root,args.experiment)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Different PPO proof')
    else:
        save(args.dest,result)
    print({k:v for k,v in result.items() if k!='records'})
