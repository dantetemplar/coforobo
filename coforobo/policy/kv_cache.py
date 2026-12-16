"""Per-episode inference state for the dense multimodal decoder."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from coforobo.policy.consolidation import (
    ARCHIVE,
    SLOTS,
    Consolidator,
    archive_grid,
    current_grid,
    merge,
    recent_grid,
    signature,
)


def _project_kv(attn, tokens, *, bias=True):
    # Standard PyTorch MHA with packed Q/K/V weights and equal head widths.
    d = attn.embed_dim
    return F.linear(tokens,attn.in_proj_weight[d:],attn.in_proj_bias[d:] if bias else None)


class _KV:
    """K/V for one attention module. Ring slots contain content, not age."""
    def __init__(self,attn,lag):
        self.attn = attn
        self.age = _project_kv(attn,lag,bias=False)
        self.storage: torch.Tensor | None = None

    def append(self,tokens,slot):
        kv = _project_kv(self.attn,tokens)
        if self.storage is None:
            # Same left padding as history_indices: one projection, repeated
            # across the empty slots only at the start of the episode.
            self.storage = kv[:,None].expand(-1,self.age.size(1),-1,-1).clone()
        else:
            self.storage[:,slot].copy_(kv)

    def attend(self,query,oldest,*,include_query=False):
        if self.storage is None:
            raise RuntimeError('Empty attention cache')
        a = self.attn
        d = a.embed_dim
        # W(content + lag) + b = cached(W content + b) + W lag. Rotate
        # the small lag table, not the large image history. K and V undergo
        # the same permutation, so no chronological copy or mask is needed.
        age = self.age.roll(oldest,1) if oldest else self.age
        kv = (self.storage+age).flatten(1,2)
        if include_query:
            # Output slots attend to one another but never enter the cache.
            q,qkv = F.linear(query,a.in_proj_weight,a.in_proj_bias).split((d,2*d),-1)
            kv = torch.cat([kv,qkv],1)
        else:
            q = F.linear(query,a.in_proj_weight[:d],a.in_proj_bias[:d])
        k,v = kv.chunk(2,-1)
        def heads(x):
            return x.unflatten(-1,(a.num_heads,d//a.num_heads)).transpose(1,2)
        y = F.scaled_dot_product_attention(heads(q),heads(k),heads(v))
        return a.out_proj(y.transpose(1,2).flatten(2))


class DenseStream:
    """An independent, bounded stream for a frozen eval model and fixed batch.

    Pass just one new frame and one sensor vector per step. Reset all batch
    lanes together; use independent streams for asynchronous environments.
    """
    def __init__(self,model):
        self.model = model
        self.reset()

    @torch.inference_mode()
    def reset(self):
        model = self.model
        if model.training:
            raise RuntimeError('Streaming requires frozen eval weights')
        self.oldest = 0
        self.batch = None
        self.motors: torch.Tensor | None = None
        self.images = [_KV(layer.multihead_attn,model.lag) for layer in model.decoder.layers]
        self.body = ([_KV(layer.self_attn,model.lag) for layer in model.decoder.layers]
                     if model.static_memory else [])

    def _advance(self,sensors):
        slot = self.oldest
        self.oldest = (slot+1)%self.model.lag.size(1)
        return slot

    @torch.inference_mode()
    def step(self,vision: torch.Tensor,sensors: torch.Tensor) -> torch.Tensor:
        model = self.model
        if model.training:
            raise RuntimeError('Streaming requires frozen eval weights')
        if (vision.ndim!=3 or sensors.ndim!=2 or len(vision)!=len(sensors) or not len(vision)
                or (self.batch is not None and len(vision)!=self.batch)):
            raise ValueError('Expected one new frame per stream lane; reset before changing batch')
        images = model.image_tokens(vision)
        motors = model.motor_tokens(sensors)
        self.batch = len(vision)
        slot = self._advance(sensors)
        x = model.queries.expand(len(vision),-1,-1)
        if not self.body:
            # Version 08 has bidirectional motor/query attention: its motor
            # hidden states change with every step. Reuse only their inputs.
            if self.motors is None:
                self.motors = motors[:,None].expand(-1,model.lag.size(1),-1,-1).clone()
            else:
                self.motors[:,slot].copy_(motors)
            body = (self.motors+model.lag.roll(self.oldest,1)).flatten(1,2)
            x = torch.cat([body,x],dim=1)
        for i,layer in enumerate(model.decoder.layers):
            self.images[i].append(images,slot)
            q = layer.norm1(x)
            if self.body:
                self.body[i].append(layer.norm1(motors),slot)
                update = self.body[i].attend(q,self.oldest,include_query=True)
            else:
                update = layer.self_attn(q,q,q,need_weights=False)[0]
            x = x+update
            x = x+self.images[i].attend(layer.norm2(x),self.oldest)
            x = x+layer.linear2(layer.activation(layer.linear1(layer.norm3(x))))
        out = model.decoder.norm(x[:,-model.queries.size(1):])
        return model.head(out)*model.scale


class _PackedKV(_KV):
    """Fixed token budget. Store the chronological K/V, never old observations."""
    def __init__(self,attn,lag,*,visual):
        super().__init__(attn,lag)
        self.visual = visual

    @staticmethod
    def _shift(entries,choice):
        if choice is None:
            return entries[:,1:]
        return merge(entries,*choice)

    def append(self,tokens,slot):
        if self.visual:
            fresh = _project_kv(self.attn,current_grid(tokens))
            if self.storage is None:
                medium = recent_grid(fresh)
                old = archive_grid(medium).repeat(1,ARCHIVE,1)
                middle = medium.repeat(1,SLOTS-ARCHIVE-1,1)
            else:
                old,medium,detail = self.storage.squeeze(2).split([ARCHIVE*2,(SLOTS-ARCHIVE-1)*16,96],dim=1)
                # Only the two frames crossing a tier boundary are pooled.
                old = torch.cat([old,archive_grid(medium[:,:16])],dim=1)
                old = self._shift(old.unflatten(1,(ARCHIVE+1,2)),slot).flatten(1,2)
                middle = torch.cat([medium[:,16:],recent_grid(detail)],dim=1)
            self.storage = torch.cat([old,middle,fresh],dim=1).unsqueeze(2)
        else:
            fresh = _project_kv(self.attn,tokens)
            if self.storage is None:
                self.storage = fresh[:,None].repeat(1,SLOTS,1,1)
            else:
                self.storage = torch.cat([self._shift(self.storage,slot),fresh[:,None]],dim=1)


class ArchiveStream(DenseStream):
    bank: Consolidator

    @torch.inference_mode()
    def reset(self):
        model = self.model
        if model.training:
            raise RuntimeError('Streaming requires frozen eval weights')
        self.oldest = 0
        self.batch = None
        self.motors = None
        self.bank = Consolidator()
        self.images = [_PackedKV(layer.multihead_attn,model.image_lags(),visual=True) for layer in model.decoder.layers]
        self.body = [_PackedKV(layer.self_attn,model.lag,visual=False) for layer in model.decoder.layers]

    def _advance(self,sensors):
        return self.bank.push(signature(sensors))
