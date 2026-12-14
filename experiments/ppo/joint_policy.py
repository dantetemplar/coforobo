"""One PPO action distribution for both arms and both hands inside the Transformer loop."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from experiments.transformer.attn_actor import TransformerActor
from experiments.transformer.attn_net import HIDDEN
from experiments.ppo.ppo import BLEND, readings

UPPER = slice(17, 45)
# Actuator order: arm including wrist, hand, opposite arm, opposite hand.
CAP = np.repeat([.0012, .003, .0012, .002], 7)
SIZE = len(CAP)
INPUTS = 221 + HIDDEN + 6 + 3*SIZE


class JointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(INPUTS, 128), nn.Tanh(), nn.Linear(128, 96), nn.Tanh(),
                                   nn.Linear(96, SIZE))
        self.critic = nn.Sequential(nn.Linear(INPUTS, 128), nn.Tanh(), nn.Linear(128, 96), nn.Tanh(),
                                    nn.Linear(96, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((SIZE,), -2.0))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-3., -1.5).exp())


def inputs(packet, order, hidden, code, prior, previous):
    error = prior[0, UPPER]-packet.q[order[UPPER]]
    velocity = prior[-1, UPPER]-prior[0, UPPER]
    obs = np.r_[readings(packet), hidden, code, error*40., velocity*10., previous]
    if obs.shape != (INPUTS,) or not np.isfinite(obs).all():
        raise ValueError('Invalid joint policy observation')
    return obs.clip(-5., 5.).astype(np.float32)


def blend(prior, previous, latent):
    delta = .3*(np.tanh(latent)-previous)
    goal = prior.copy()
    goal[:, UPPER] += CAP*(previous+BLEND*delta)
    return goal, previous+delta


def batch(records, rewards, gamma=.995, lam=.96):
    """Held windows extend the preceding transition. No gradient on unexecuted actions."""
    if not records:
        raise ValueError('No executed policy decisions')
    ticks, obs, actions, logp, values = (np.array(items) for items in zip(*records, strict=True))
    if ticks[0] != 0 or np.any(np.diff(ticks) <= 0) or ticks[-1] >= len(rewards):
        raise ValueError('Invalid transition boundaries')
    advantage = np.zeros(len(values))
    stop, future, next_value = len(rewards), 0., 0.
    for i in reversed(range(len(values))):
        start = ticks[i]
        duration = stop-start
        gain = np.dot(rewards[start:stop], gamma**np.arange(duration))
        delta = gain + gamma**duration*next_value - values[i]
        future = delta + (gamma*lam)**duration*future
        advantage[i] = future
        next_value, stop = values[i], start
    return dict(obs=obs, actions=actions, old_logp=logp, advantages=advantage, returns=values+advantage)


def load_actor(base, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    net = JointNet()
    net.load_state_dict(state['model'])
    actor = JointActor(base, net, checkpoint=checkpoint)
    expected = state['config']['frozen']
    for key, suffix in [('actor', '/actor.pt'), ('vision', '/vision.pt')]:
        if [v for k, v in expected.items() if k.endswith(suffix)] != [actor.models[key]]:
            raise ValueError('Different Transformer or vision weights')
    return actor


class JointActor(TransformerActor):
    policy_name = 'joint_ppo'

    def __init__(self, base, agent, *, explore=False, checkpoint=None):
        super().__init__(base)
        self.agent = agent.eval()
        self.explore = explore
        self.previous = np.zeros(SIZE)
        self.samples = []
        self.offsets = []
        if checkpoint is not None:
            self.models['joint_ppo'] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()

    def decode(self, hidden, code):
        # Context sees the actually issued goals. Only the spline join needs the
        # nominal endpoint, so the prior residual is never added twice.
        sent = self.last
        self.last = sent.copy()
        self.last[UPPER] -= CAP*self.previous
        try:
            return super().decode(hidden, code)
        finally:
            self.last = sent

    @torch.no_grad()
    def act_packet(self, rgb, packet, order):
        sent = self.last.copy()
        prior, hidden, novelty = super().act_packet(rgb, packet, order)
        if self.records[-1][1]:
            self.offsets.append(self.previous.copy())
            return prior, hidden, novelty
        nominal_start = sent[UPPER]-CAP*self.previous
        if np.max(abs(prior[0, UPPER]-nominal_start)) > .025:
            from coforobo.world.grind import CycleError
            self.offsets.append(self.previous.copy())
            raise CycleError('Discontinuous nominal action')
        x = inputs(packet, order, hidden, self.code, prior, self.previous)
        obs = torch.from_numpy(x)
        dist = self.agent.distribution(obs)
        latent = dist.sample() if self.explore else dist.mean
        if not torch.isfinite(latent).all():
            raise ValueError('Invalid PPO output')
        self.samples.append((len(self.records)-1, x, latent.numpy(), dist.log_prob(latent).sum().item(),
                             self.agent.critic(obs).item()))
        goal, self.previous = blend(prior, self.previous, latent.numpy())
        self.last = goal[-1].copy()
        self.offsets.append(self.previous.copy())
        return goal, hidden, novelty

    def diagnostics(self):
        return dict(**super().diagnostics(), joint_delta_rad=np.array(self.offsets)*CAP)
