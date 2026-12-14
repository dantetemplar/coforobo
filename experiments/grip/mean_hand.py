"""Fixed equal-weight continuous pressure network, one input and no router."""
import torch
from torch import nn

from experiments.grip.fine_features import FinePress


class MeanPress(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([FinePress() for _ in range(3)])

    def forward(self,x):
        # Exactly the same input including causal history for every member.
        # Average after each learned confidence and bound, before the one
        # shared low-pass / slew limiter. No mode or winner selection.
        values = [head(x) for head in self.heads]
        return tuple(torch.stack(v,dim=0).mean(0) for v in zip(*values,strict=True))
