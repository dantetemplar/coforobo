"""Actor-critic for the Stage 1b state-space expert (state-only, no pixels)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.physics import policy_device


class RunningNorm:
    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.count = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == 1:
            batch = batch[None]
        n = len(batch)
        if n == 0:
            return
        mean = batch.mean(axis=0)
        m2 = ((batch - mean) ** 2).sum(axis=0)
        if self.count == 0:
            self.mean[:] = mean
            self.m2[:] = m2
            self.count = n
            return
        delta = mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.m2 += m2 + delta ** 2 * self.count * n / total
        self.count = total

    @property
    def var(self) -> np.ndarray:
        return self.m2 / max(1, self.count)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        x = np.asarray(batch, dtype=np.float64)
        if self.count == 0:
            return np.clip(x, -10., 10.)
        z = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(z, -10., 10.)

    def state(self) -> dict:
        return dict(dim=self.dim, count=self.count, mean=self.mean.tolist(), m2=self.m2.tolist())

    def load(self, data: dict) -> None:
        self.dim = int(data['dim'])
        self.count = int(data['count'])
        self.mean = np.asarray(data['mean'], dtype=np.float64)
        self.m2 = np.asarray(data['m2'], dtype=np.float64)


@dataclass
class NetConfig:
    obs_dim: int
    priv_dim: int
    act_dim: int = 29
    hidden: int = 256
    log_std: float = -.7


class ActorCritic(nn.Module):
    """Tanh-squashed diagonal Gaussian actor and separate privileged critic."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        def block(dim: int, out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(dim, cfg.hidden), nn.Tanh(),
                nn.Linear(cfg.hidden, cfg.hidden), nn.Tanh(),
                nn.Linear(cfg.hidden, out),
            )
        self.actor = block(cfg.obs_dim, cfg.act_dim)
        self.critic = block(cfg.obs_dim + cfg.priv_dim, 1)
        self.log_std = nn.Parameter(torch.full((cfg.act_dim,), cfg.log_std))
        for module in (self.actor, self.critic):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, np.sqrt(2))
                    nn.init.zeros_(layer.bias)
            head = module[-1]
            assert isinstance(head, nn.Linear)
            if module is self.actor:
                nn.init.zeros_(head.weight)  # deterministic iteration 0 = hybrid baseline
            else:
                nn.init.orthogonal_(head.weight, 1.)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def value(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([obs, priv], dim=-1)).squeeze(-1)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mu = self.actor(obs)
        log_std = self.log_std.clamp(-4., 1.)
        return torch.distributions.Normal(mu, log_std.exp())

    def sample(self, obs: torch.Tensor, priv: torch.Tensor):
        dist = self.dist(obs)
        u = dist.sample()
        logp = dist.log_prob(u).sum(-1)
        value = self.value(obs, priv)
        action = torch.tanh(u)
        entropy = dist.entropy().sum(-1)
        return action, u, logp, value, entropy

    def evaluate_actions(self, obs: torch.Tensor, priv: torch.Tensor, u: torch.Tensor):
        dist = self.dist(obs)
        logp = dist.log_prob(u).sum(-1)
        value = self.value(obs, priv)
        entropy = dist.entropy().sum(-1)
        return logp, value, entropy


class ExpertPolicy:
    """Inference wrapper for closed-loop DAgger queries."""

    def __init__(self, path: Path | str) -> None:
        payload = torch.load(Path(path), map_location='cpu', weights_only=True)
        cfg = NetConfig(**payload['net'])
        self.device = policy_device()
        self.model = ActorCritic(cfg).to(self.device)
        self.model.load_state_dict(payload['state'])
        self.model.eval()
        self.obs_norm = RunningNorm(cfg.obs_dim)
        self.obs_norm.load(payload['obs_norm'])
        self.priv_norm = RunningNorm(cfg.priv_dim)
        self.priv_norm.load(payload['priv_norm'])
        self.cfg = cfg
        self.meta = payload.get('meta', {})

    @torch.no_grad()
    def act(self, obs: np.ndarray, priv: np.ndarray) -> np.ndarray:
        x = torch.tensor(self.obs_norm(obs), dtype=torch.float32,device=self.device)[None]
        return torch.tanh(self.model.mean(x))[0].cpu().numpy().astype(np.float64)

    def label(self, env) -> tuple[np.ndarray, np.ndarray]:
        """Query on a live student rollout. Return 50 Hz residual and next PD target."""
        if self.meta.get('controller') != 'hybrid-v1' or self.meta.get('env') != asdict(env.cfg):
            raise ValueError('Checkpoint and hybrid controller differ')
        action = self.act(*env.observe())
        return action, env.preview(action)

    @torch.no_grad()
    def value(self, obs: np.ndarray, priv: np.ndarray) -> float:
        x = torch.tensor(self.obs_norm(obs), dtype=torch.float32,device=self.device)[None]
        p = torch.tensor(self.priv_norm(priv), dtype=torch.float32,device=self.device)[None]
        return float(self.model.value(x, p)[0])


def save_policy(path: Path | str, model: ActorCritic, obs_norm: RunningNorm,
                priv_norm: RunningNorm, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(net=asdict(model.cfg), state=model.state_dict(),
                   obs_norm=obs_norm.state(), priv_norm=priv_norm.state(), meta=meta)
    torch.save(payload, path)


def load_checkpoint(path: Path | str) -> tuple[ActorCritic, RunningNorm, RunningNorm, dict]:
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    cfg = NetConfig(**payload['net'])
    model = ActorCritic(cfg)
    model.load_state_dict(payload['state'])
    obs_norm = RunningNorm(cfg.obs_dim)
    obs_norm.load(payload['obs_norm'])
    priv_norm = RunningNorm(cfg.priv_dim)
    priv_norm.load(payload['priv_norm'])
    return model, obs_norm, priv_norm, payload.get('meta', {})
