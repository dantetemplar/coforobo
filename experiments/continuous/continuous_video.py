"""Real-time side-by-side rollouts with received stereo crops below each scene."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import RISE, shot
from experiments.common.press_cell import Station
from experiments.paired.paired_scene import PREFIX


def render(folders, dest):
    if dest.exists() or dest.with_suffix('.partial.mp4').exists():
        raise FileExistsError(dest)
    views = []
    with ExitStack() as stack:
        for folder in folders:
            info = json.loads((folder/'result.json').read_text())
            if info['push'] or info['blind']:
                raise ValueError('Expected ordinary visible streams')
            model, _ = Station.from_record(info['domain']).build()
            renderer = stack.enter_context(mj.Renderer(model, height=540, width=704))
            with np.load(folder/'world.npz') as data:
                views.append((model, mj.MjData(model), renderer, data['qpos'], data['rgb']))

        def frame(t):
            columns = []
            for m, d, renderer, q, rgb in views:
                d.qpos[:] = q[t]
                mj.mj_forward(m, d)
                top = shot(renderer, d, 189, -51, .625, [.344, .01, 1.123-RISE])
                slot = (t-PREFIX)//100
                eyes = np.zeros((288, 704, 3), dtype=np.uint8)
                if 0 <= slot < len(rgb):
                    eyes[:] = np.hstack(rgb[slot]).repeat(2, 0).repeat(2, 1)
                columns.append(np.vstack([top, eyes]))
            image = Image.fromarray(np.hstack(columns))
            if t == 5520:
                with dest.with_suffix('.jpg').open('xb') as f:
                    image.save(f, format='JPEG', quality=95)
            return image
        n = min(len(v[3]) for v in views)
        encode(dest, (frame(t) for t in range(0, n, 1000//FPS)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('folders', type=Path, nargs=2)
    args = p.parse_args()
    render(args.folders, args.dest)
