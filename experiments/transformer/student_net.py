"""Causal action heads. No task, simulator, equipment pose, or episode counters."""
import torch
from torch import nn
from torch.nn import functional as F


def pixels(x):
    return F.avg_pool2d(x.flatten(0, 1).float(), 2).reshape(*x.shape[:2], -1)


class MotorMemory(nn.Module):
    """Learn a visual action proposal and recurrent write strength jointly by BPTT."""
    def __init__(self, width=1024):
        super().__init__()
        self.register_buffer('indices', torch.zeros(width, dtype=torch.long))
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.visual = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU())
        self.action = nn.Linear(48, 2)
        self.write = nn.Sequential(nn.Linear(45+48, 48), nn.SiLU(), nn.Linear(48, 1))

    @torch.no_grad()
    def fit_features(self, x, target):
        # Rank stereo pixels by covariance with motor PCs, not equipment coordinates.
        # Use training scenes only. Center within each posture for feature selection.
        dx = x-x.mean(0)
        dy = target-target.mean(0)
        corr = torch.einsum('bti,btd->tid', dx, dy)/len(dx)
        relevance = (corr.norm(dim=-1)/dx.square().mean(0).sqrt().clamp_min(3.)).mean(0)
        self.indices.copy_(relevance.topk(len(self.indices)).indices)
        selected = x.index_select(-1, self.indices)
        self.center.copy_(selected.mean((0, 1)))
        self.scale.copy_(selected.std((0, 1)).clamp_min(6.))

    def forward(self, x, q, memory=None):
        values = (x.index_select(-1, self.indices)-self.center)/self.scale
        features = self.visual(values.clamp(-5., 5.))
        candidate = self.action(features)
        weight = self.write(torch.cat([features, q], -1)).sigmoid()
        if memory is None:
            memory = torch.zeros_like(candidate[:, 0])
        actions = []
        for new, gain in zip(candidate.unbind(1), weight.unbind(1), strict=True):
            memory = memory + gain*(new-memory)
            actions.append(memory)
        return torch.stack(actions, 1), weight.squeeze(-1)


class GripMemory(nn.Module):
    """Learn how much to incorporate the streaming visual proposal from its logit and joint context."""
    def __init__(self):
        super().__init__()
        self.write = nn.Sequential(nn.Linear(46, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, joints, logits):
        x = torch.cat((joints, (logits / 6.).clamp(-3., 3.).unsqueeze(-1)), dim=-1)
        return self.write(x).sigmoid()


class HandAction(nn.Module):
    """Discrete action distribution: use next motor chunk or sustain the last command."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(7+7+33))
        self.register_buffer('scale', torch.ones(7+7+33))
        self.net = nn.Sequential(nn.Linear(len(self.mean), 48), nn.SiLU(), nn.Linear(48, 24),
                                 nn.SiLU(), nn.Linear(24, 2))

    def forward(self, x):
        return self.net(((x-self.mean)/self.scale).clamp(-5, 5))
