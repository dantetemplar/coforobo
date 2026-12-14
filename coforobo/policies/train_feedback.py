"""Train the dynamic stereo head and a residual PPO actor on cached approach tracks.

This is a low-dimensional tracking environment, NOT a full-body PPO simulation.
The state changed by each action is the predicted grasp target; physical contact
and task completion are evaluated separately by the MuJoCo referee.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from coforobo.perception.eye_feedback import normalize, pixels

OUT = Path(__file__).resolve().parents[2] / 'out'


def export(params, prefix, net):
    for i, layer in enumerate(net[::2]):
        params[prefix + 'w' + str(i)] = layer.weight.detach().numpy().T.copy()
        if layer.bias is not None:
            params[prefix + 'b' + str(i)] = layer.bias.detach().numpy()


def perception(images, xy, split, params):
    n, steps = xy.shape[:2]
    x = torch.from_numpy(pixels(images.reshape(n*steps, 2, 32, 32)))
    y = xy.flatten(0, 1)
    center = x[:split*steps].mean(0)
    x = x - center
    params['mean'] = center.numpy()
    model = nn.Sequential(nn.Linear(x.size(1), 128), nn.Tanh(), nn.Linear(128, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    for epoch in range(100):
        for ids in torch.randperm(split*steps).split(128):
            batch = x[ids]
            pred = model(batch + .008*torch.randn_like(batch))
            loss = (pred - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
    export(params, 'eye', model)
    with torch.no_grad():
        return model(x).view(n, steps, 2)


def distribution(actor, obs, sigma):
    # Share a temporal correction network across the two mat axes. The odd
    # mapping precludes a persistent directional bias at zero innovation.
    return Normal(actor(obs).squeeze(-1), sigma)


@torch.no_grad()
def collect(actor, critic, measurements, truth, sigma):
    batch, steps, _ = truth.shape
    # Training proxy for the initial StereoNet estimate: jittered labels,
    # not exact positions. Deployment always uses the actual RGB prediction.
    target = truth[:, 0] + torch.randn(batch, 2)*.025
    history = measurements[:, :1].transpose(1, 2).repeat(1, 1, 3)
    transitions = []
    for t in range(1, steps):
        history = torch.cat([measurements[:, t, :, None], history[:, :, :-1]], -1)
        obs = history - target[:, :, None]
        dist = distribution(actor, obs, sigma)
        action = dist.sample()
        value = critic(obs).squeeze(-1)
        target = (target + action.clamp(-.7, .7)).clamp(-1.06, 1.06)
        # No privileged observation of the slide: only the reward uses truth at t.
        error = target - truth[:, t]
        reward = .25 * torch.exp(-100*error.square()) - error.abs() - .12*action.square()
        if t == steps-1:
            reward *= 3
        transitions.append((obs, action, dist.log_prob(action), value, reward))
    x, action, logp, value, rewards = [torch.stack(items) for items in zip(*transitions)]
    advantage = torch.zeros_like(rewards)
    gae, next_value = 0., 0.
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + .94*next_value - value[t]
        gae = delta + .94*.90*gae
        advantage[t] = gae
        next_value = value[t]
    returns = advantage + value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    return [a.flatten(0, 2) for a in (x, action, logp, advantage, returns)]


def train_actor(measurements, truth, params):
    actor = nn.Sequential(nn.Linear(3, 24, bias=False), nn.Tanh(), nn.Linear(24, 1, bias=False))
    critic = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))
    nn.init.zeros_(actor[2].weight)
    opt = torch.optim.Adam([{'params': actor.parameters(), 'lr': .002},
                            {'params': critic.parameters(), 'lr': .003}])
    for update in range(180):
        sigma = .14 * (.012 / .14)**(update/179)
        x, actions, logp, adv, returns = collect(actor, critic, measurements, truth, sigma)
        for epoch in range(4):
            for i in torch.randperm(len(logp)).split(1024):
                dist = distribution(actor, x[i], sigma)
                ratio = (dist.log_prob(actions[i]) - logp[i]).exp()
                clipped = torch.minimum(adv[i]*ratio, adv[i]*ratio.clamp(.8, 1.2))
                value_loss = (critic(x[i]).squeeze(-1) - returns[i]).square().mean()
                loss = -clipped.mean() + .5*value_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), .5)
                opt.step()
        if update % 30 == 0:
            print('PPO', update, 'mean return', round(returns.mean().item(), 3), flush=True)
    export(params, 'actor', actor)
    return actor


@torch.no_grad()
def benchmark(actor, observations, truth):
    # Same noisy initial read for both policies on disjoint test tracks.
    initial = truth[:, 0] + torch.randn_like(truth[:, 0])*.025
    target = initial.clone()
    history = observations[:, :1].transpose(1, 2).repeat(1, 1, 3)
    for t in range(1, observations.size(1)):
        history = torch.cat([observations[:, t, :, None], history[:, :, :-1]], -1)
        delta = actor(history-target[:, :, None]).squeeze(-1)
        target = (target + delta.clamp(-.7, .7)).clamp(-1.06, 1.06)
    results = {}
    for name, estimate in [('initial', initial), ('last_frame', observations[:, -1]), ('ppo', target)]:
        error = (estimate - truth[:, -1]).norm(dim=1)*14
        results[name] = dict(mean_mm=error.mean().item(), max_mm=error.max().item())
    return results


def calibrate(params, pred, truth):
    # Upper envelope of apparent movement (occlusion and sensor noise)
    # on stationary parts of PPO-training tracks, never the test split.
    recent = np.lib.stride_tricks.sliding_window_view(pred, 3, axis=1)
    offsets = np.linalg.norm(np.median(recent, axis=-1) - pred[:, :1], axis=2)
    still = np.linalg.norm(truth[:, 2:] - truth[:, :1], axis=2) < .1/14
    params['threshold'] = offsets[still].max()


def main():
    torch.manual_seed(217)
    torch.set_num_threads(2)
    with np.load(OUT / 'feedback/feedback_data.npz') as data:
        images = data['patches']
        truth = torch.tensor(normalize(data['xy']), dtype=torch.float32)
    split, test = len(images)*7//12, len(images)*10//12
    params = {}
    pred = perception(images, truth, split, params)
    print('Tracking network error (mm):', (pred[split:]-truth[split:]).norm(dim=2).mean().item()*14)
    actor = train_actor(pred[split:test], truth[split:test], params)
    calibrate(params, pred[split:test].numpy(), truth[split:test].numpy())
    score = benchmark(actor, pred[test:], truth[test:])
    report = dict(vision_tracks=split, ppo_tracks=test-split, held_out=len(images)-test,
                  updates=180, transitions=(test-split)*(truth.size(1)-1)*180, errors=score)
    print(report)
    np.savez_compressed(OUT / 'feedback/feedback.npz', **params)
    (OUT / 'feedback/feedback_training.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
