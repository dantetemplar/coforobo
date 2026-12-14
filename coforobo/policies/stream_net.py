"""Causal action correction network used on top of the frozen DINO chunk policy."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coforobo.perception.dino_encoder import crop


def stereo_patch(rgb):
    """Fixed pixel bounds, no alignment to privileged target or head coordinates."""
    pair = crop(rgb)[:, 48:112, 74:154]
    return pair.mean(-1).astype(np.uint8)


def preprocess(frames):
    b, t = frames.shape[:2]
    # 2x2 antialiasing. Preserve grayscale contrast across both eyes.
    x = F.avg_pool2d(frames.flatten(0, 1).float(), 2) / 255.
    return x.view(b, t, 2, 32, 40)


class StreamNet(nn.Module):
    """Stereo + encoder observations + initial DINO joint memory -> updated actions.

    This is not a pose network. Its regression targets are four principal
    components of the teacher's left-arm commands. A separate logit estimates
    whether an update is warranted, supervised only in offline training.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(45))
        self.register_buffer('scale', torch.ones(45))
        self.features = nn.Sequential(
            nn.Conv2d(2, 12, 3, padding=1, stride=2), nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=1, stride=2), nn.SiLU(),
            nn.Flatten(), nn.Linear(16 * 8 * 10, 96), nn.SiLU(),
        )
        self.sensors = nn.Sequential(nn.Linear(45, 24), nn.SiLU())
        self.cell = nn.GRU(96 + 24 + 4, 80, batch_first=True)
        self.head = nn.Sequential(nn.Linear(80 + 4, 96), nn.SiLU(), nn.Linear(96, 5))

    def forward(self, images, joints, initial, hidden=None):
        b, t = images.shape[:2]
        v = self.features(images.flatten(0, 1)).reshape(b, t, -1)
        q = self.sensors(((joints - self.mean) / self.scale).clamp(-4, 4))
        original = initial[:, None, :].expand(-1, t, -1)
        outputs, hidden = self.cell(torch.cat((v, q, original), dim=2), hidden)
        raw = self.head(torch.cat((outputs, original), dim=2))
        return original + raw[:, :, :4], raw[:, :, 4], hidden
