"""Load and run a distilled privileged teacher (DAgger student of the scripted tracker).

Checkpoints come from the probe modes track_distill[_gru][_full] of coforobo.expert.cycle_ppo and are
saved to /runs/distill/<label>.pt on the Modal volume. Inputs: the Cycle2 observation (privileged,
317 values) and the cycle phase features of the tracker row (decisions since the parked start).
Output: the full AMO-36 command for Cycle2.step2 with env.t_mix = 0 (or for Cycle.step after shape()).

    teacher = DistilledTeacher.load('d5_relaxed_full.pt', device='cuda')
    teacher.reset(n_worlds)
    a = teacher.act(obs, row)       # row: (n,) long tensor, decisions since the start of the cycle
"""
from __future__ import annotations

import torch

from coforobo.expert.cycle_ppo import DistillGRU, DistillNet


class DistilledTeacher:
    def __init__(self, net: torch.nn.Module, rows: int, recurrent: bool):
        self.net, self.rows, self.recurrent = net.eval(), rows, recurrent
        self.h = None

    @classmethod
    def load(cls, path, device='cpu') -> DistilledTeacher:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        recurrent = ckpt.get('kind') == 'gru'
        net = DistillGRU(ckpt['inputs'], ckpt['hidden']) if recurrent else DistillNet(ckpt['inputs'])
        net.load_state_dict(ckpt['state_dict'])
        return cls(net.to(device), int(ckpt['phase_rows']), recurrent)

    def reset(self, n: int | None = None):
        """Start of a cycle for all worlds (the GRU hidden state is cleared)."""
        self.h = None

    @torch.no_grad()
    def act(self, obs: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        x = torch.cat((obs, DistillNet.phase(row, self.rows)), 1)
        if not self.recurrent:
            return self.net(x)
        a, self.h = self.net(x[:, None], self.h)
        return a[:, 0]
