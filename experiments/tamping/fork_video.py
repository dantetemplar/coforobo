"""Close-up of the grinder rest. Replay recorded poses at normal speed, never run a policy."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import RISE, shot
from experiments.common.cell_view import SurfaceView
from experiments.common.press_cell import Station


def camera(ms):
    if ms < 8080:
        return 328, -26, .222
    if ms < 13200:
        return 306, -10, .366
    if ms < 18200:
        return 324, -15, .479
    if ms < 20600:
        return 327, -18, .275
    return 305, -12, .405


def render(folder, compare=None):
    meta = json.loads((folder/'initial.json').read_text())
    if meta['failure'] or meta['domain']['pulse']:
        raise ValueError('Expected an uninterrupted ordinary demonstration')
    model, _ = Station.from_record(meta['domain']).build()
    model.vis.global_.offwidth = 1280
    data = mj.MjData(model)
    with np.load(folder/'world.npz') as w:
        poses, dose, fields = w['qpos'], w['dose'], w['fields']
    output = folder/'fork.mp4'
    if compare:
        if output.exists() or output.with_suffix('.partial.mp4').exists():
            raise FileExistsError(output)
        previous = json.loads((compare/'initial.json').read_text())
        if meta['domain']['seed'] != previous['domain']['seed']:
            raise ValueError('Expected matching resets')
        old = render(compare)
    with mj.Renderer(model, height=720, width=1280) as renderer:
        view = SurfaceView(renderer)

        def frame(i, fixed=False):
            data.qpos[:] = poses[i]
            mj.mj_forward(model, data)
            view.set(model, fields[i//100], dose[i-1], i)
            angles = (324, -20, .241) if fixed else camera(i)
            centre = data.body('grinder').xpos+[0., 0., (.154 if 13200 <= i < 18200 else .133)-RISE]
            return Image.fromarray(shot(view, data, *angles, centre))

        images = [frame(i, True) for i in (5800, 13000)]
        if compare:
            # Matched real frames from two distinct episodes, not an edited pose.
            panel = Image.new('RGB', (1604, 904), '#181f28')
            for i, pair in enumerate(zip(old, images, strict=True)):
                for j, im in enumerate(pair):
                    panel.paste(im.resize((800, 450), Image.Resampling.LANCZOS), (804*j, 454*i))
            with (folder/'comparison.jpg').open('xb') as f:
                panel.save(f, format='JPEG', quality=96)
            for name, image in zip(('empty', 'seated'), images, strict=True):
                with (folder/(name+'.jpg')).open('xb') as f:
                    image.save(f, format='JPEG', quality=96)
            encode(output, (frame(i) for i in range(5200, 24600, 1000//FPS)))
        return images


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--compare', type=Path, required=True)
    args = parser.parse_args()
    render(args.folder, args.compare)
