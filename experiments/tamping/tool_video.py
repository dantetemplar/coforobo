"""Synchronized close-ups of both physical grasps, no graphic overlays or slow motion."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import RISE, shot
from experiments.common.appearance import before
from experiments.tamping.grain_view import GrainView
from experiments.common.powder import Batch, Powder, VERSION
from experiments.common.tamp_scene import scene
from experiments.common.tool_geometry import refined_record


def render(folder, output=None):
    report = json.loads((folder/'result.json').read_text())
    if report['environment'] != VERSION:
        raise ValueError('Expected Puck-3 recording')
    output = output or folder/'hands.mp4'
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    with np.load(folder/'world.npz') as src:
        powder = Powder(Batch(**report['batch']))
        m = scene(src['truth'], powder=powder, refined=refined_record(report))
        poses, dose, depth = src['qpos'], src['dose'], src['depth']
    m.vis.global_.offwidth = max(720, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(640, m.vis.global_.offheight)
    m.geom('grounds').size[0] = .02655
    data = mj.MjData(m)
    with mj.Renderer(m, height=640, width=720) as renderer:
        view = GrainView(renderer, powder)

        def frame(i):
            data.qpos[:] = poses[i]
            view.fill = before(dose, i)
            powder.depth = depth[i]
            powder.apply(m, view.fill)
            mj.mj_forward(m, data)
            if i < 30000:
                basket = data.body('basket')
                point = basket.xpos+basket.xmat.reshape(3, 3) @ [-.12/np.sqrt(2), -.12/np.sqrt(2), .008]
                cameras = [(138, -7, .206), (302, -13, .229)]
            else:
                point = data.body('tamper').xpos+[0., 0., .052]
                cameras = [(155, -12, .195), (225, -6, .195)]
            views = [shot(view, data, *cam, point-[0., 0., RISE]) for cam in cameras]
            pair = Image.fromarray(np.hstack(views))
            if i in (5600, 36600, 39120, 43000):
                with output.with_name(f'{output.stem}_{i}.jpg').open('xb') as f:
                    pair.save(f, format='JPEG', quality=96)
            return pair

        times = [i for start, end in ((2280, 7040), (33000, 45760))
                 for i in range(start, min(end, len(poses)), 1000//FPS)]
        encode(output, (frame(i) for i in times))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
