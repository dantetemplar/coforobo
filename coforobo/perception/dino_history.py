"""Collect paired RGB and encoder memory keys from training-only physical rollouts."""
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from coforobo.perception.head_camera import ROWS, COLS, capture
from coforobo.world.pickup_bc import worker_model
from coforobo.policies.policy_data import record
from coforobo.world.robot import OUT


def demo(job):
    index, scene = job
    states = record((index, scene, True), return_states=True)
    if states is None:
        raise RuntimeError('Physical teacher did not finish')
    return states


def main():
    with np.load(OUT / 'policy/policy_actions.npz') as data:
        scenes = data['x'][data['verified'][:4]]
    with ProcessPoolExecutor(2) as pool:
        episodes = list(pool.map(demo, enumerate(scenes)))
    import torch
    from coforobo.perception.dino_chunks import CHUNK
    from coforobo.perception.dino_encoder import Dino, crop
    torch.set_num_threads(3)
    encoder = Dino()
    model = worker_model()
    grinder = model.body('grinder').pos[:2].copy()
    data = mj.MjData(model)
    keys = []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for scene, states in zip(scenes, episodes, strict=True):
            model.body('grinder').pos[:2] = grinder + scene[3:]
            images = []
            for q in states[:26666:CHUNK]:
                data.qpos[:] = q
                mj.mj_forward(model, data)
                images.append(crop(capture(renderer, data).rgb))
            tokens = encoder(np.stack(images))
            keys.append(tokens[:, -1].half().numpy())
            print('Encoded episode', len(keys), flush=True)
    np.save(OUT / 'dino_history.npy', np.stack(keys))


if __name__ == '__main__':
    main()
