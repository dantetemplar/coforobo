"""Distill the two-arm IK corrections into a residual controller from teacher labels."""
import argparse
import json

import mujoco as mj
import numpy as np
import torch
from torch import nn

from . import OUT, TASK
from .baseline import Baseline, pose_error
from .library import directory

CHECKPOINT = OUT / "bc/arms_bc.pt"


def features(d, side, q, body, goal, rotation):
    # The reference joint pose, side, and Cartesian tracker error are available
    # at inference. No Jacobian, future action or expert correction is an input.
    return np.concatenate(([side], d.qpos[q], pose_error(d, body, goal, rotation) * 100))


class Expert(Baseline):
    def correct(self, side, q, body, goal, rotation):
        d = self.data
        mj.mj_kinematics(self.model, d)
        x = features(d, side, q, body, goal, rotation)
        super().correct(side, q, body, goal, rotation)
        self.rows.append(np.concatenate((x, (d.qpos[q] - x[1:8]) * 100)))


def collect(model, split, repeats, rng):
    # Use torso disturbances from episode 0 (training) plus small synthetic
    # perturbations. Never feed an evaluation rollout into training.
    with np.load(OUT / "wbc/wbc_rollout.npz") as archive:
        states = archive["qpos"].astype(float)
    files = sorted(directory(split).glob("dk1_*.npz"))
    if not files:
        raise ValueError("Build the DK1 library first")
    rows = []
    for path in files:
        with np.load(path) as archive:
            clip = dict(archive)
        teacher = Expert(model, clip)
        teacher.rows = rows
        for trial in range(repeats):
            for i in range(len(clip["phase"]) - 1):
                state = states[i % len(states)].copy()
                if trial or split == "test":
                    state[:3] += rng.normal(0., .003, 3)
                    waist = model.joint("robot/waist_yaw_joint").qposadr[0]
                    state[waist:waist+3] += rng.normal(0., .005, 3)
                teacher.arms_target(state, i)
        print(path.stem, len(rows), flush=True)
    samples = torch.from_numpy(np.array(rows, dtype=np.float32))
    return samples[:, :14], samples[:, 14:]


class ArmNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(8))
        self.register_buffer("scale", torch.ones(8))
        # Learn a pose-dependent 7x6 map. Exactly zero correction at zero error.
        self.mapping = nn.Sequential(nn.Linear(8, 96), nn.SiLU(), nn.Linear(96, 96),
                                     nn.SiLU(), nn.Linear(96, 42))

    def forward(self, x):
        matrix = self.mapping((x[:, :8] - self.center) / self.scale).reshape(-1, 7, 6)
        return torch.bmm(matrix, x[:, 8:, None]).squeeze(-1)


class Clone(Baseline):
    """Use learned corrections on both arms; still use the common PD feedforward."""
    def __init__(self, model, clip, checkpoint=CHECKPOINT):
        super().__init__(model, clip)
        self.net = ArmNet()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.net.eval()

    @torch.no_grad()
    def correct(self, side, q, body, goal, rotation):
        mj.mj_kinematics(self.model, self.data)
        x = features(self.data, side, q, body, goal, rotation)
        delta = self.net(torch.tensor(x, dtype=torch.float32)[None])[0].numpy() / 100
        self.data.qpos[q] += delta


def train(epochs):
    # Import mjlab before WBC's task registry to initialize its entry points.
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    torch.manual_seed(42)
    cfg = load_env_cfg(TASK, play=True)
    model = Scene(cfg.scene, device="cpu").compile()
    x, y = collect(model, "train", 2, np.random.default_rng(42))
    net = ArmNet()
    net.center.copy_(x[:, :8].mean(0))
    net.scale.copy_(x[:, :8].std(0).clamp_min(.1))
    optim = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=.00008)
    for epoch in range(epochs):
        for ids in torch.randperm(len(x)).split(512):
            loss = (net(x[ids]) - y[ids]).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        schedule.step()
        if epoch % 10 == 0:
            print(f"epoch {epoch}, last batch MSE (scaled): {loss.item():.6f}", flush=True)
    torch.save(net.state_dict(), CHECKPOINT)
    xt, yt = collect(model, "test", 1, np.random.default_rng(71))
    net.eval()
    with torch.no_grad():
        err = (net(xt) - yt) / 100
        report = dict(train_samples=len(x), test_samples=len(xt), epochs=epochs,
                      test_mae_rad=err.abs().mean().item(),
                      test_p95_rad=err.abs().quantile(.95).item(),
                      zero_mae_rad=(yt / 100).abs().mean().item())
    (OUT / "bc/arms_bc.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    train(parser.parse_args().epochs)
