"""Asymmetric residual PPO. The actor is defined separately in bare_residual.

The critic gets measured tool displacement/tilt and actual loads. Only the
simulator supplies rewards. No time, nominal matching, stage, coffee weight
or success-label loss. A local task terminates after one frozen BC forecast.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from experiments.bare.bare_residual import INPUTS,AXES,Motor
from experiments.ppo.ppo import gae

PRIVILEGED = 13


def privileged(cell):
    """Value function only. Body frames are computed from the current qpos."""
    q = cell.data.qpos
    x,y,z = q[53:56]-cell.model.body('grinder').pos
    a,b,c,d = q[56:60]
    normal = np.array([2*(b*d+a*c),2*(c*d-a*b)])
    s = cell.trace
    # The first sample after reset has no newly solved reactions. The previous
    # actual loads are preserved by the training reset, never sent to the actor.
    return np.concatenate(([x*100,y*100,(z-.152)*100,(q[55]-cell.level_z)*100],
                           normal*50,s['grip_n'][-1]/10.,s['fork_pads_n'][-1]/4.,
                           [s['base_n'][-1]/5.,q[52]*150.])).clip(-5.,5.).astype('f')


def reward(grip,pads,base,tilt,failed):
    """Score stable three-finger contact and smooth support, not a trajectory.

    Both the fork and the mat can provide physical support. A free hold can
    earn grip credit, but not the support bonus. No extra force credit above
    moderate load; excess compression, tilt and load disparity cost reward.
    """
    if not len(grip):
        return -4.
    pressure = pads.sum(1)+base
    held = np.clip((grip.min(1)-.5)/4.,0.,1.)
    useful = np.clip(pressure/1.6,0.,1.)
    both = np.clip(pads.min(1)/.45,0.,1.)
    overload = np.maximum(pressure-5.,0.)/4.
    excess = np.maximum(grip.sum(1)-34.,0.)/12.
    cost = .2*overload**2+.18*excess**2+.06*tilt**2+.025*abs(pads[:,0]-pads[:,1])
    score = .25*held+.38*useful+.22*both-cost
    return float(score.clip(-2.,1.).mean())-(4. if failed else 0.)


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Motor()
        self.critic = nn.Sequential(nn.Linear(INPUTS+PRIVILEGED,64),nn.Tanh(),nn.Linear(64,48),
                                    nn.Tanh(),nn.Linear(48,1))
        self.log_std = nn.Parameter(torch.full((len(AXES),),-1.10))

    def distribution(self,x):
        return Normal(self.actor(x),self.log_std.clamp(-2.2,-.55).exp())

    def value(self,x,truth):
        return self.critic(torch.cat((x,truth),dim=-1)).squeeze(-1)


def batch(records):
    x,truth,action,logp,v,r = [np.asarray(c,dtype='f') for c in zip(*records,strict=True)]
    adv = gae(r,v,gamma=.985,lam=.94)
    return dict(obs=x,privileged=truth,latent=action,old_logp=logp,old_value=v,reward=r,
                advantage=adv,returns=v+adv)


def update(agent,optimizer,episodes,epochs=5):
    data = {k:torch.as_tensor(np.concatenate([ep[k] for ep in episodes]),dtype=torch.float32)
            for k in episodes[0]}
    if not all(torch.isfinite(x).all() for x in data.values()):
        raise ValueError('Non-finite training data')
    obs,truth,latent,old,adv = [data[k] for k in ('obs','privileged','latent','old_logp','advantage')]
    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1.e-8)
    with torch.no_grad():
        logp = agent.distribution(obs).log_prob(latent).sum(-1)
        torch.testing.assert_close(logp,old,atol=2.e-5,rtol=0.)
        torch.testing.assert_close(agent.value(obs,truth),data['old_value'],atol=2.e-5,rtol=0.)
    losses = []
    for _ in range(epochs):
        for ids in torch.randperm(len(old)).split(128):
            dist = agent.distribution(obs[ids])
            ratio = (dist.log_prob(latent[ids]).sum(-1)-old[ids]).exp()
            policy = -torch.minimum(adv[ids]*ratio,adv[ids]*ratio.clamp(.8,1.2)).mean()
            value = (agent.value(obs[ids],truth[ids])-data['returns'][ids]).square().mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = policy+.5*value-.001*entropy+.025*dist.mean.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(agent.actor.parameters())+[agent.log_std],.5,error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(agent.critic.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append((policy.item(),value.item(),entropy.item()))
        with torch.no_grad():
            change = agent.distribution(obs).log_prob(latent).sum(-1)-old
            kl = (change.exp()-1.-change).mean().item()
            clipped = ((change.exp()-1.).abs()>.2).float().mean().item()
            if kl>.025:
                break
    p,v,e = np.mean(losses,axis=0).tolist()
    return dict(transitions=len(old),minibatches=len(losses),policy_loss=p,value_loss=v,entropy=e,
                approximate_kl=kl,clip_fraction=clipped,mean_reward=float(data['reward'].mean()))
