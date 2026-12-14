"""Fit spatial token compression only on training images, split by scene."""
import numpy as np
import torch

from coforobo.perception.dino_encoder import CACHE, OUT

TRAIN = 1568
WIDTH = 8


def fit():
    torch.manual_seed(18)
    torch.set_num_threads(3)
    source = np.load(CACHE, mmap_mode='r')
    # Per patch PCA keeps spatial structure and limits CPU training memory.
    means, projections, features = [], [], []
    for layer in range(source.shape[1]):
        x = torch.from_numpy(source[:, layer].copy()).view(len(source), 240, 384)
        for block in x.split(12, dim=1):
            v = block.transpose(0, 1).float()
            mean = v[:, :TRAIN].mean(1, keepdim=True)
            v -= mean
            _, _, proj = torch.pca_lowrank(v[:, :TRAIN], q=WIDTH+6, center=False, niter=2)
            proj = proj[:, :, :WIDTH]
            z = v @ proj
            # Use a common scale per token to retain fine spatial differences.
            scale = z[:, :TRAIN].square().mean((1, 2), keepdim=True).sqrt().clamp(min=.008)
            means.append(mean[:, 0])
            projections.append(proj / scale)
            features.append((z / scale).transpose(0, 1))
        print('PCA layer', layer, flush=True)
    np.savez(OUT / 'dino/dino_features.npz', mean=torch.cat(means).numpy(), proj=torch.cat(projections).numpy(),
             features=torch.cat(features, 1).numpy().reshape(len(source), 3, 2, 10, 12, WIDTH))


if __name__ == '__main__':
    fit()
