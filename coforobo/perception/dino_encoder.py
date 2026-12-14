"""Frozen Meta DINOv2 ViT-S/14 patch features for the H2 binocular input."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out'
SOURCE = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'
SHA256 = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
WEIGHTS = ROOT / 'data/dino/dinov2_vits14_pretrain.pth'
CACHE = OUT / 'dino/dino_tokens.npy'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch():
    if WEIGHTS.exists() and digest(WEIGHTS) == SHA256:
        return
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    temp = WEIGHTS.with_suffix('.partial')
    urlretrieve(SOURCE, temp)
    if digest(temp) != SHA256:
        raise ValueError('Bad DINOv2 checkpoint checksum')
    temp.replace(WEIGHTS)


def crop(rgb):
    # The same fixed field of view as the stored teacher observations. No
    # tracking, world geometry, segmentation, depth or camera extrinsics.
    if rgb.shape != (2, 448, 544, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected two H2 RGB images')
    return rgb[:, 200:344, 164:340]


class Dino:
    """Inference-only ViT-S/14, using the official state dict without hub code."""
    def __init__(self):
        if digest(WEIGHTS) != SHA256:
            raise ValueError('Unexpected DINOv2 weights')
        self.params = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        self.graph = None
        position = self.params['pos_embed']
        grid = position[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=(10.1/37, 12.1/37), mode='bicubic', align_corners=False)
        self.position = torch.cat([position[:, :1], grid.flatten(2).transpose(1, 2)], dim=1)

    @torch.no_grad()
    def accelerate(self, *, graph=True):
        """Move just this frozen ViT to CUDA, retaining a synchronous CPU interface.

        Capture the fixed single-stereo-pair graph only after warmup. No input
        or output activation is reused across calls other than graph storage.
        """
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use the optional accel environment')
        if self.position.is_cuda:
            raise RuntimeError('Encoder is already on CUDA')
        self.params = {k: v.cuda() for k, v in self.params.items()}
        self.position = self.position.cuda()
        if graph:
            self.static_input = torch.zeros((2, 140, 168, 3), device='cuda').permute(0, 3, 1, 2)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward(self.static_input)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_output = self._forward(self.static_input)
        return self

    @torch.no_grad()
    def __call__(self, images):
        if images.shape[1:] != (2, 144, 176, 3) or images.dtype != np.uint8:
            raise ValueError('Expected a batch of stereo workspace patches')
        x = torch.from_numpy(np.ascontiguousarray(images[:, :, 2:-2, 4:-4])).float()
        x = (x / 255. - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
        x = x.flatten(0, 1).permute(0, 3, 1, 2)
        if self.graph is not None and len(images) == 1:
            self.static_input.copy_(x)
            self.graph.replay()
            return self.static_output.cpu()
        return self._forward(x.to(self.position.device)).cpu()

    def _forward(self, x):
        p = self.params
        batch = len(x) // 2
        x = F.conv2d(x, p['patch_embed.proj.weight'], p['patch_embed.proj.bias'], stride=14)
        x = torch.cat([p['cls_token'].expand(len(x), -1, -1), x.flatten(2).transpose(1, 2)], 1)
        x = x + self.position
        outputs = []
        for i in range(12):
            prefix = f'blocks.{i}.'

            def norm(a, name):
                return F.layer_norm(a, (384,), p[prefix+name+'.weight'], p[prefix+name+'.bias'], 1e-6)

            def linear(a, name):
                return F.linear(a, p[prefix+name+'.weight'], p[prefix+name+'.bias'])

            qkv = linear(norm(x, 'norm1'), 'attn.qkv').view(len(x), 121, 3, 6, 64)
            z = F.scaled_dot_product_attention(*qkv.permute(2, 0, 3, 1, 4).unbind(0))
            x = x + p[prefix+'ls1.gamma'] * linear(z.transpose(1, 2).reshape_as(x), 'attn.proj')
            z = F.gelu(linear(norm(x, 'norm2'), 'mlp.fc1'))
            x = x + p[prefix+'ls2.gamma'] * linear(z, 'mlp.fc2')
            if i in (0, 3, 11):
                z = F.layer_norm(x[:, 1:], (384,), p['norm.weight'], p['norm.bias'], 1e-6)
                outputs.append(z.reshape(batch, 2, 120, 384))
        return torch.stack(outputs, dim=1)


def cache():
    fetch()
    encoder = Dino()
    with np.load(OUT / 'policy/policy_images.npz') as data:
        images = data['patches']
    partial = CACHE.with_suffix('.partial.npy')
    tokens = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float16,
                                       shape=(len(images), 3, 2, 120, 384))
    for i in range(0, len(images), 8):
        tokens[i:i+8] = encoder(images[i:i+8]).numpy()
        if i % 64 == 0:
            print('DINOv2:', i, '/', len(images), flush=True)
    tokens.flush()
    partial.replace(CACHE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.fetch_only:
        fetch()
    else:
        cache()
