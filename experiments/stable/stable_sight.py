"""Continuous motor-conditioned visual representation. No pose output or key bank."""
import numpy as np
import torch

from coforobo.perception.dino_encoder import SHA256, Dino

# Fixed sensor windows in the 176x144 binocular image. No detection or tracking.
WINDOWS = ((88, 158, 75, 141), (7, 85, 10, 78), (124, 154, 62, 94))
WIDTHS = (3, 2, 2)


def crop(rgb):
    if rgb.shape != (2, 448, 544, 3) or rgb.dtype != np.uint8:
        raise ValueError('Expected raw binocular RGB')
    return rgb[:, 192:336, 160:336].copy()


def patches(encoder, frames):
    generator = torch.Generator().manual_seed(30719)
    projection = torch.randn(384, 16, generator=generator)/np.sqrt(384)
    return (encoder(frames) @ projection).numpy().reshape(len(frames), 3, 2, 10, 12, 16)


def features(images, tokens, region):
    x, stop, y, end = WINDOWS[region]
    local = []
    coarse = []
    for i, shift in enumerate((0, 15)):
        a, b = max(0, x-shift), stop-shift
        roi = images[:, i, y:end, a:b]
        # A monotone brightness transform preserves edges on the dark handle.
        lum = (roi @ np.array([.30, .58, .12], dtype='f')+2.)**.5
        local.append(lum.reshape(len(lum), -1))
        part = tokens[:, :, i, y//14:(end+13)//14, a//14:(b+13)//14]
        coarse.append(part.reshape(len(lum), -1))
    return np.hstack(local), np.hstack(coarse)


class Stereo:
    def __init__(self, path, *, gpu=False):
        with np.load(path) as data:
            if data['dino'].item() != SHA256:
                raise ValueError('Unexpected frozen encoder')
            self.params = [(data[f'mean{i}'], data[f'w{i}']) for i in range(len(WIDTHS))]
        self.encoder = Dino()
        if gpu:
            self.encoder.accelerate(graph=False)

    def read(self, rgb):
        batch = crop(rgb)[None]
        z = patches(self.encoder, batch)
        codes = []
        for i, (mu, w) in enumerate(self.params):
            x = np.hstack(features(batch, z, i))
            codes.append(((x-mu) @ w)[0])
        return np.concatenate(codes)
