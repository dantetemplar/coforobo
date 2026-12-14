"""On-policy, 10 Hz residual PPO on top of frozen camera-conditioned H2 commands."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

# Actuator order in pickup.xml. Pitch of each ankle is owned by the balance
# servo. No fictitious actions for those two axes in the likelihood ratio.
AXES = np.delete(np.arange(45), [5, 11])
# Radians. Lower body, waist, neck, left arm/hand, right arm/hand.
LIMIT = np.repeat([.00035, .0006, .00035, .002, .003, .0016, .001], [12, 3, 2, 7, 7, 7, 7])
LIMIT[[5, 11]] = 0.
ACTIONS = len(AXES)
# q, dq, tau, two IMUs, tactile; learned command error and velocity, visual
# command code, last residual; plus a causal memory of the sensor channels.
SENSORS = 221
INPUTS = 2*SENSORS + 2*45 + 6 + ACTIONS
U = np.linspace(.01, 1., 100)[:, None]
BLEND = U**2*(3.-2.*U)
TORQUE_SCALE = np.repeat([15., 20., 8., 3., 1.], [12, 3, 14, 2, 14])


def readings(packet):
    imu = packet.imu.copy()
    imu[:, 0] -= 1.
    imu[:, 9] -= 9.81
    imu[:, :7] *= 5.
    return np.concatenate((packet.q, packet.dq, packet.tau/TORQUE_SCALE,
                           imu.ravel(), packet.touch.ravel()/5.)).clip(-4., 4.)


def network(outputs):
    return nn.Sequential(nn.Linear(INPUTS, 128), nn.Tanh(), nn.Linear(128, 96), nn.Tanh(), nn.Linear(96, outputs))


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = network(ACTIONS)
        self.critic = network(1)
        # Exactly recover the frozen base with the initial deterministic policy.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((ACTIONS,), -1.6))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-2.8, -1.3).exp())


class Residual:
    """One instance per episode. No reset parameters, simulator state or clock."""
    def __init__(self, agent, order, deterministic=False):
        self.agent = agent
        self.order = order
        self.deterministic = deterministic
        self.memory = None
        self.last = np.zeros(45)
        self.records = []

    @torch.no_grad()
    def adjust(self, packet, chunk, code):
        if chunk.shape != (100, 45) or code.shape != (6,):
            raise ValueError('Unexpected base action or visual memory')
        x = readings(packet)
        if self.memory is None:
            self.memory = x.copy()
        self.memory += .25*(x-self.memory)
        obs = np.concatenate((x, self.memory, (chunk[0]-packet.q[self.order])*50.,
                              (chunk[-1]-chunk[0])*10., code, self.last[AXES])).clip(-5., 5.)
        obs = torch.as_tensor(obs, dtype=torch.float32)
        dist = self.agent.distribution(obs)
        latent = dist.mean if self.deterministic else dist.sample()
        # Use the Gaussian latent for the PPO ratio: both policies share the
        # same deterministic tanh/bounds/filter mapping into joint commands.
        logp = dist.log_prob(latent).sum().item()
        value = self.agent.critic(obs).item()
        self.records.append((obs.numpy(), latent.numpy(), logp, value))
        delta = np.zeros(45)
        delta[AXES] = .4*(latent.tanh().numpy()-self.last[AXES])
        correction = LIMIT*(self.last + BLEND*delta)
        self.last += delta
        return chunk + correction

    def batch(self, rewards):
        if not self.records or len(self.records) != len(rewards):
            raise ValueError('Decision/reward count mismatch')
        obs, actions, logp, values = (np.asarray(column) for column in zip(*self.records))
        advantage = gae(rewards, values)
        return dict(obs=obs, actions=actions, old_logp=logp, advantages=advantage, returns=values+advantage)


def gae(rewards, values, gamma=.995, lam=.96):
    """All trajectories end in an actual task terminal (including failure)."""
    if len(rewards) != len(values):
        raise ValueError('Mismatched value targets')
    out = np.empty(len(rewards))
    future = next_value = 0.
    for i in reversed(range(len(rewards))):
        future = rewards[i] + gamma*next_value - values[i] + gamma*lam*future
        out[i] = future
        next_value = values[i]
    return out


def update(agent, optimizer, episodes, epochs=4, minibatch=256):
    batch = {key: torch.as_tensor(np.concatenate([ep[key] for ep in episodes]), dtype=torch.float32)
             for key in episodes[0]}
    if not all(torch.isfinite(v).all() for v in batch.values()):
        raise ValueError('Nonfinite rollout')
    adv = batch['advantages']
    batch['advantages'] = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    with torch.no_grad():
        old = agent.distribution(batch['obs']).log_prob(batch['actions']).sum(-1)
        torch.testing.assert_close(old, batch['old_logp'], atol=1e-4, rtol=0.)
    losses = []
    for _ in range(epochs):
        for idx in torch.randperm(len(adv)).split(minibatch):
            x, a = batch['obs'][idx], batch['actions'][idx]
            dist = agent.distribution(x)
            logratio = dist.log_prob(a).sum(-1) - batch['old_logp'][idx]
            ratio = logratio.exp()
            advantage = batch['advantages'][idx]
            policy = -torch.minimum(advantage*ratio, advantage*ratio.clamp(.8, 1.2)).mean()
            value = (agent.critic(x).squeeze(-1)-batch['returns'][idx]).square().mean()
            # Anchor to the pretrained action prior, not to a labelled pose.
            loss = policy + .5*value + .02*dist.mean.square().mean() - .0001*dist.entropy().sum(-1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append((policy.item(), value.item()))
        with torch.no_grad():
            change = agent.distribution(batch['obs']).log_prob(batch['actions']).sum(-1) - batch['old_logp']
            kl = (change.exp()-1.-change).mean().item()
            if kl > .025:
                break
    return dict(transitions=len(adv), policy_loss=float(np.mean(losses, axis=0)[0]),
                value_loss=float(np.mean(losses, axis=0)[1]), approx_kl=kl, minibatches=len(losses))
