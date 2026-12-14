"""Compare a policy pickup and an offline teacher pickup on the same initial pose at 1x."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.world.pickup import SCENE
from coforobo.render.stream_video import encode
from coforobo.render.video_layout import DIM, GOLD, INK, TEAL, WHITE, label
from experiments.common.feedback_video import frame_times
from experiments.tamping.scoop import support


def load(folder):
    report = json.loads((folder/'result.json').read_text())
    if not report.get('task_success', report.get('completed')):
        raise ValueError('Cannot compare an incomplete pickup')
    with np.load(folder/'world.npz') as w:
        if bool(w['interrupted']) or float(w['dt']) != .001 or 'disturbance' in w:
            raise ValueError('Expected an unforced physical record at 1 kHz')
        q = w['qpos']
        lift = np.flatnonzero((q[:, 55]-q[0, 55] > .11) & (w['grip_n'].min(1) > .5))[0]
    return report, q, int(lift)


def compare(normal, hook, output):
    a, b = load(normal), load(hook)
    if a[0].get('policy') != 'transformer' or not b[0].get('teacher'):
        raise ValueError('Expected policy at left, teacher at right')
    np.testing.assert_array_equal(a[0]['scene'], b[0]['scene'])
    np.testing.assert_array_equal(a[1][0, 53:60], b[1][0, 53:60])
    if output.exists() or output.with_suffix('.jpg').exists():
        raise FileExistsError(output)
    model = mj.MjModel.from_xml_path(str(SCENE))
    data = mj.MjData(model)
    model.vis.global_.offwidth = max(768, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(576, model.vis.global_.offheight)
    cam = mj.MjvCamera()
    cam.distance, cam.elevation = .28, -5
    cam.azimuth = a[0]['scene'][2]
    with mj.Renderer(model, height=576, width=768) as renderer:
        def frame(delta):
            canvas = Image.new('RGB', (1600, 780), INK)
            draw = ImageDraw.Draw(canvas)
            for i, (_, q, lift) in enumerate((a, b)):
                left = 20+792*i
                data.qpos[:] = q[lift+delta]
                mj.mj_forward(model, data)
                cam.lookat[:] = data.geom('handle').xpos+[0., 0., .023]
                renderer.update_scene(data, camera=cam)
                canvas.paste(Image.fromarray(renderer.render()), (left, 85))
                label(draw, left+8, 41, ('Transformer · текущий захват', 'ИК · подхват пальцами снизу')[i],
                      28, (WHITE, TEAL)[i], True)
                label(draw, left+758, 41, f'{(lift+delta)/1000:.2f} с', 23, DIM, align='rm')
                try:
                    thumb, middle, index = support(model, data)
                    line = f'Указательный {index:+.1f}   /   Средний {middle:+.1f}   /   Большой {thumb:+.1f} мм'
                except ValueError:
                    line = 'Нет контакта всех трёх пальцев'
                label(draw, left+8, 699, line, 22, GOLD)
            label(draw, 800, 751, 'Контакты относительно оси ручки  ·  минус — ниже  ·  синхронизация по подъёму на 110 мм  ·  ×1',
                  19, DIM, align='mm')
            return canvas

        frame(120).save(output.with_suffix('.jpg'), quality=94)
        encode(output, (frame(ms-3200) for ms in frame_times(4000)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('normal', type=Path)
    parser.add_argument('hook', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.normal, args.hook, args.output)
