"""Text-free 1x replay of a recorded H2 teacher. Never run or retry the controller here."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import shot
from experiments.common.appearance import before
from experiments.tamping.grain_view import GrainView
from experiments.common.powder import Batch, Powder, VERSION
from experiments.common.tamp_scene import assets, scene, surface


def camera(ms):
    # Only the audience camera changes. Keep both tools visible during pickup and release.
    if 1600 <= ms < 6000 or 28200 <= ms < 35600 or ms >= 41700:
        return 190, -25, .39, [.39, -.015, .833]
    if 10000 <= ms < 20200:
        return 302, -25, .84, [.395, .235, .955]
    if 35600 <= ms < 37800 or 40400 <= ms < 41700:
        return 187, -21, .53, [.38, -.01, .887]
    if 37800 <= ms < 40400:
        return 196, -12, .266, [.381, .043, .818]
    return 304, -29, 1.33, [.29, .094, 1.063]


def render(folder, short=False):
    report = json.loads((folder/'result.json').read_text())
    expected = assets()
    powder = None
    if report['environment'] == VERSION:
        expected['environment'] = VERSION
        powder = Powder(Batch(**report['batch']))
    if any(report[k] != v for k, v in expected.items()):
        raise ValueError('Different equipment')
    output = folder/('tamp.mp4' if short else 'cycle.mp4')
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    with np.load(folder/'world.npz') as log:
        from experiments.common.tool_geometry import refined_record
        model = scene(log['truth'], powder=powder, refined=refined_record(report))
        poses, dose, depth = log['qpos'], log['dose'], log['depth']
    start = 28200 if short else 0
    if len(poses) <= start:
        raise ValueError('No frames in range')
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 1280)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 720)
    data = mj.MjData(model)
    with mj.Renderer(model, height=720, width=1280) as renderer:
        view = GrainView(renderer, powder) if powder else renderer
        if powder:
            model.geom('grounds').size[0] = .02655
        stages = report['stages_ms']

        def frame(i):
            fill = before(dose, i)
            if powder:
                powder.depth = depth[i]
                powder.apply(model, fill)
                view.fill = fill
            else:
                surface(model, fill, depth[i])
            data.qpos[:] = poses[i]
            mj.mj_forward(model, data)
            angle = camera(i)
            if powder and 37800 <= i < stages.get('clear', len(poses)):
                angle = (194, -14, .243, [*poses[i, 53:55], .816])
            return Image.fromarray(shot(view, data, *angle))

        if short:
            views = (34400, 37400, 39160, 40360, 46200)
            if powder:
                views = (34400, 37400, stages.get('brake', 39000), stages.get('clear', 40400), len(poses)-1)
            for i in views:
                if i < len(poses):
                    with (folder/f'view_{i}.jpg').open('xb') as f:
                        frame(i).save(f, format='JPEG', quality=95)
        encode(output, (frame(i) for i in range(start, len(poses), 1000//FPS)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--short', action='store_true')
    args = parser.parse_args()
    render(args.folder, args.short)
