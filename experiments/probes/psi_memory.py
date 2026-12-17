"""Optional observation memory for Psi0, not a deployed policy.

One buffer per episode. Read before planning, commit once after planning.
Store pre-AdaLN observations only; queries and conditioned K/V depend on flow time.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

# Zero-based Action Expert block indices, NOT Qwen layer indices.
BLOCKS = (2,5,8,11)
HALF_LIVES = (1.,5.,20.)


class ObservationMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.bank = None

    def read(self,block):
        if self.bank is None or block not in BLOCKS:
            return None
        return self.bank[BLOCKS.index(block)]

    @torch.no_grad()
    def commit(self,grid,robot,*,dt=.1):
        """grid: [4,H,W,D] projected image tokens only; robot: [4,D].

        Use delivered observation spacing, never the number of denoising steps.
        FP32 accumulation prevents the slow trace from stalling in BF16.
        """
        if (grid.ndim!=4 or grid.shape[0]!=len(BLOCKS) or min(grid.shape[1:3])<2
                or robot.shape!=(4,grid.shape[-1]) or not math.isfinite(dt) or dt<=0):
            raise ValueError('Invalid observation or delivery interval')
        vision = F.adaptive_avg_pool2d(grid.float().movedim(-1,1),(2,2)).flatten(2).transpose(1,2)
        frame = torch.cat((vision,robot.float().expand(len(BLOCKS),-1,-1)),dim=1)
        # Initialize with real signals, not zeros that reveal buffer warm-up.
        if self.bank is None:
            self.bank = frame[:,None].repeat(1,1+len(HALF_LIVES),1,1)
        else:
            if self.bank[:,0].shape!=frame.shape:
                raise ValueError('Observation width changed during episode')
            rates = frame.new_tensor([1.,*[-math.expm1(-math.log(2)*dt/h) for h in HALF_LIVES]])
            self.bank = torch.lerp(self.bank,frame[:,None],rates[None,:,None,None])
            self.bank[:,0].copy_(frame)


class MemoryRead(nn.Module):
    """Reuse a block's Q, norm1_obs, add_k/v_proj and norm_added_k.

    Call before attn.to_out.0. The original attention softmax is untouched.
    Pass memory=None to ablate history even after training. Batched form:
    q,base [B,H,T,Dh]; memory [B,4,8,D]; temb [B,D].
    """
    def __init__(self,heads=24):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(1+len(HALF_LIVES),heads))

    def forward(self,base,q,memory,temb,block):
        if memory is None:
            return base
        b,h,t,d = q.shape
        if (memory.shape!=(b,len(self.gate),8,h*d) or base.shape!=q.shape
                or h!=self.gate.shape[1] or temb.shape!=(b,h*d)):
            raise ValueError('Invalid attention or memory shape')
        attn = block.attn
        obs = block.norm1_obs(memory.flatten(1,2).to(q.dtype),temb)
        def heads(x):
            return x.reshape(b,len(self.gate),8,h,d).transpose(2,3)
        k = attn.norm_added_k(heads(attn.add_k_proj(obs)))
        v = heads(attn.add_v_proj(obs))
        # Each scale has its own normalization and gate. No softmax dilution
        # of the live observation, even with a fully populated buffer.
        values = F.scaled_dot_product_attention(q[:,None],k,v)
        gain = self.gate.tanh().to(values.dtype)[None,:,:,None,None]
        return base+(values*gain).sum(1)
