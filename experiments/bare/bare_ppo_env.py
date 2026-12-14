"""Short on-policy tasks from verified pre-contact states, native MuJoCo only.

One reset consumes one freshly inferred 300 ms field5 spline. Only the BC
controller is frozen. Every 20 ms the residual sees *this rollout's* sensors.
No demonstrations or future states are used as actions or reward targets.
"""
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_ppo import Agent,batch,privileged,reward
from experiments.bare.bare_ppo_reset import KEYS,restore,start
from experiments.bare.bare_residual import PERIOD,LIMIT,features,blend,readings
from experiments.common.proprio import Packet
from experiments.common.stable_review import load


def history(state):
    return np.stack([readings(Packet(**{k:state['recent_'+k][j] for k in Packet.__annotations__}))
                     for j in range(100)])


def slice_reward(c,first,failed):
    s = c.trace
    q = np.asarray(s['qpos'][first:])
    if not len(q):
        return -4.
    angle = np.degrees(np.arccos((1.-2.*np.square(q[:,57:59]).sum(1)).clip(-1.,1.)))
    return reward(*(np.asarray(s[k][first:]) for k in ('grip_n','fork_pads_n','base_n')),angle,failed)


class Task:
    def __init__(self,root,index):
        folder = root/f'anchor{index}'
        plan = load(root/'plan.json')
        self.info = info = load(folder/'index.json')
        seed = info['seed']
        if (seed!=plan['train'][index] or seed in plan['held'] or seed>=10**9 or
                info['weights']!={k:plan[k] for k in ('actor','visual')}):
            raise ValueError('Different training seed or policy')
        self.c = start(BareStation.draw(seed))
        self.states = {}
        self.inputs = {}
        self.loads = {}
        source = Path(info['source'])/'world.npz'
        if digest(source)!=info['world']:
            raise ValueError('Changed source')
        with np.load(source) as w:
            past = {k:w[k] for k in ('grip_n','fork_pads_n','base_n')}
        for row in info['rows']:
            query = row['query']
            path = folder/f'{query}.npz'
            if digest(path)!=row['sha256']:
                raise ValueError('Changed solver state')
            with np.load(path) as w:
                data = dict(w)
            self.inputs[query] = history(data)
            self.states[query] = data
            self.loads[query] = {k:v[row['tick']-1] for k,v in past.items()}
        with np.load(folder/'reference.npz') as data:
            self.reference = dict(data)

    @torch.no_grad()
    def simulate(self,agent,query,forecast,*,training=False,verify=False):
        c = self.c
        restore(c,self.states[query])
        signals = self.inputs[query].copy()
        for k,value in self.loads[query].items():
            c.trace[k].append(value)
        truth = privileged(c)
        for k in self.loads[query]:
            c.trace[k].clear()
        # Only ctrl has a cadence prefix; other lists start empty.
        skip = len(c.trace['ctrl'])
        goal = c.model.qpos0.copy()
        offset = np.zeros(len(LIMIT))
        samples = []
        error = None
        for block in np.split(forecast,len(forecast)//PERIOD):
            first = len(c.trace['qpos'])
            x = features(signals,block[0],offset)
            obs = torch.from_numpy(x)
            dist = agent.distribution(obs)
            a = dist.sample() if training else dist.mean
            value = agent.value(obs,torch.from_numpy(truth))
            logp = dist.log_prob(a).sum()
            try:
                command,offset = blend(block,offset,a.numpy().astype(float),c.model.actuator_ctrlrange,c.prev)
                for target in command:
                    goal[c.pos] = target
                    error = c.step(goal)
                    if error:
                        break
                    signals[:-1] = signals[1:]
                    signals[-1] = readings(c.controller.history[-1][0])
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                error = str(exc)
            score = slice_reward(c,first,error is not None)
            samples.append((x,truth,a.numpy(),logp.item(),value.item(),score))
            if error:
                break
            truth = privileged(c)
        steps = len(c.trace['qpos'])
        if verify:
            if training or offset.any():
                raise ValueError('Only zero residual can be a parity check')
            for k in KEYS:
                actual = np.asarray(c.trace[k][skip if k=='ctrl' else 0:])
                np.testing.assert_array_equal(actual,self.reference[f'{query}_{k}'])
            np.testing.assert_array_equal(forecast[:steps],self.reference[f'{query}_nominal'])
            if steps<300 and error!=self.info['failure']:
                raise ValueError('Different terminal failure')
        grip = np.asarray(c.trace['grip_n'])
        pads = np.asarray(c.trace['fork_pads_n'])
        base = np.asarray(c.trace['base_n'])
        result = dict(seed=self.info['seed'],query=query,samples=steps,failure=error,
                      reward=sum(s[-1] for s in samples),grip_min_N=float(grip.min()) if steps else None,
                      dual_ms=int((pads.min(1)>.05).sum()) if steps else 0,
                      support_ms=int(((pads.sum(1)>.25)|(base>.5)).sum()) if steps else 0)
        return result,batch(samples)


# Each single-process executor owns its models and resets; no MjData crosses
# process boundaries. Controller weights and network inputs are always CPU.
TASKS = {}


def worker(root,index,weights,queries,forecasts,seed,mode):
    torch.set_num_threads(1)
    if index not in TASKS:
        TASKS[index] = Task(root,index)
    agent = Agent().eval()
    agent.load_state_dict(weights)
    torch.manual_seed(seed)
    return [TASKS[index].simulate(agent,k,forecast,training=mode=='train',verify=mode=='zero')
            for k,forecast in zip(queries,forecasts,strict=True)]
