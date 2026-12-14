"""Two close views of the same offline grasp experiment, plus physical contact readouts at 1x."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place
from coforobo.render.stream_video import encode
from coforobo.render.video_layout import CORAL, DIM, GOLD, INK, PANEL, TEAL, WHITE, label
from experiments.common.feedback_video import frame_times


def render(folder):
    out = folder/'palm.mp4'
    if out.exists() or out.with_suffix('.jpg').exists():
        raise FileExistsError(out)
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    m = mj.MjModel.from_xml_path(str(SCENE))
    place(m, w['truth'][:3])
    d = mj.MjData(m)
    m.vis.global_.offwidth = max(768, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(576, m.vis.global_.offheight)
    n = len(w['qpos'])
    lift = 1000*(w['basket_xyz'][:, 2]-w['basket_xyz'][0, 2])
    gaps = np.cumsum((lift > 10.) & (w['mat_N'] < .1) & (w['load_N'].sum(1) == 0))
    with mj.Renderer(m, height=576, width=768) as renderer:
        def frame(i):
            d.qpos[:] = w['qpos'][i]
            mj.mj_forward(m, d)
            canvas = Image.new('RGB', (1600, 900), INK)
            draw = ImageDraw.Draw(canvas)
            label(draw, 28, 43, 'H2   /   Подхват и перенос в ладонь', 29, WHITE, True)
            label(draw, 1128, 43, 'Симуляция · эксперимент ИК', 21, DIM, align='rm')
            label(draw, 1564, 43, f'{i/1000:05.2f} с   ×1', 25, TEAL, True, 'rm')
            for k, (off, elevation) in enumerate(((60, -21), (0, -7))):
                cam = mj.MjvCamera()
                cam.azimuth = w['truth'][2]+off
                cam.elevation = elevation
                cam.distance = .345 if k == 0 else .30
                cam.lookat[:] = d.geom('handle').xpos+[0., 0., .012]
                renderer.update_scene(d, camera=cam)
                canvas.paste(Image.fromarray(renderer.render()), (24+784*k, 86))
            span = slice(max(0, i-39), i+1)
            measured = w['palm_sleeve_N'][span].mean()
            digits = w['load_N'][span, :3].mean(0)
            items = [('Подъём корзины', f'{lift[i]:.0f} мм', WHITE),
                     ('Наклон корзины', f'{w["tilt_deg"][i]:.1f}°', GOLD),
                     ('Пальцы в контакте', f'{(digits > .5).sum()} из 3', WHITE),
                     ('Ручка на ладони', f'{measured:.1f} Н', TEAL if measured > .5 else DIM)]
            for k, (title, value, color) in enumerate(items):
                x = 24+392*k
                draw.rounded_rectangle((x, 684, x+376, 813), 12, fill=PANEL)
                label(draw, x+20, 718, title, 21, DIM)
                label(draw, x+20, 771, value, 35, color, True)
            label(draw, 29, 855, f'Без контакта в воздухе: {gaps[i]} мс суммарно', 22,
                  CORAL if gaps[i] else DIM, True)
            label(draw, 1564, 855, 'Пустой рожок · 380 г', 21, DIM, align='rm')
            return canvas

        frame(n-1).save(out.with_suffix('.jpg'), quality=95)
        encode(out, (frame(i) for i in frame_times(n)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    render(p.parse_args().folder)
