"""1x external replay and a separate synchronous explanatory section, never actor inputs."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.render.stream_video import encode, FPS
from coforobo.render.video_layout import RISE, shot, font
from experiments.common.bed import FLOOR, POINTS, ZONE
from experiments.common.cell_video import camera
from experiments.common.cell_view import SurfaceView
from experiments.common.press_cell import Station, LIP, VERSION


def section(d, surface, force, height):
    canvas = Image.new('RGB', (540, height), '#0e1722')
    draw = ImageDraw.Draw(canvas)
    white, grey, green, gold = '#e2edf6', '#9dafc1', '#69e4cd', '#f4b65b'

    def label(x, y, msg, size, color, bold=False):
        draw.text((x, y), msg, fill=color, font=font(size, bold), anchor='lm')

    label(32, 54, 'Корзина в разрезе', 29, white, True)
    label(32, 95, 'Профиль слоя по центру', 20, grey)
    scale, centre, lip = 6.35, 270, 320
    floor = lip+(LIP-FLOOR)*1000*scale
    basket, tool = d.body('basket'), d.body('tamper')
    r = basket.xmat.reshape(3, 3).T
    pos = r @ (tool.xpos-basket.xpos)*1000
    normal = r @ tool.xmat.reshape(3, 3)[:, 2]
    cut = np.flatnonzero(POINTS[:, 1] == np.min(POINTS[POINTS[:, 1] > 0, 1]))
    for i in cut:
        x = centre+POINTS[i, 0]*954*scale
        z = lip+(LIP-surface[i])*1000*scale
        draw.rectangle((x-6, z, x+6, floor), '#a5653d')
        draw.line((x-6, z, x+6, z), '#dc9a60', 2)
    draw.line([(centre-190, lip), (centre-190, floor-20), (centre-175, floor),
               (centre+175, floor), (centre+190, floor-20), (centre+190, lip)], grey, 5)
    # Meridional profile of the foot in the basket frame (no decorative movement).
    if np.linalg.norm(pos[:2]) < 5 and pos[2] < 30:
        face = lip+(LIP*1000-pos[2])*scale
        def point(x, z):
            return centre+scale*(pos[0]+x+normal[0]*z), face-scale*(z-normal[0]*x)
        outline = [(-28.6, 0), (28.6, 0), (29, .4), (29, 10.5), (28, 11.6), (14, 16.4),
                   (-14, 16.4), (-28, 11.6), (-29, 10.5), (-29, .4)]
        if face > 226:
            draw.polygon([point(x, z) for x, z in outline], fill='#b9ccdd')
            draw.line((point(-28.6, 0), point(28.6, 0)), green, 4)
    draw.line((46, lip, 494, lip), gold, 2)
    label(36, 534, 'Вертикальная нагрузка', 21, grey)
    label(36, 579, f'{max(0., force):.1f} Н', 34, green, True)
    label(36, 643, 'Средняя толщина слоя', 21, grey)
    label(36, 687, f'{(surface.mean()-FLOOR)*1000:.2f} мм', 31, white, True)
    return canvas


def held_camera(t, stages, q):
    """Keep the handle, heel and left fingers in frame throughout the tamp."""
    if t < stages['lower']:
        return 270, -84, .51, [.364, .024, q[55]-RISE]
    if t < stages['approach_tamper']:
        return 270, -84, .51, [.364, .024, .828]
    if t < stages['carry']:
        return 179, -28, .52, [.365, .012, .843]
    if t < stages['vertical']+480:
        return 270, -79, .49, [.365, .017, .862]
    if t < stages['clear']+300:
        return 280, -12, .33, [.371, .05, .815]
    if t < stages['park']:
        return 179, -26, .53, [.365, .012, .86]
    return 270, -80, .447, [.363, .012, .79]


def render(folder, short):
    info = json.loads((folder/'initial.json').read_text())
    report = json.loads((folder/'result.json').read_text())
    if info['environment'] != VERSION or not report['success']:
        raise ValueError('Expected completed palm press')
    stage = info['stages']
    output = folder/('section.mp4' if short else 'cycle.mp4')
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    model, _ = Station.from_record(info['domain']).build()
    model.vis.global_.offwidth = 1280
    d = mj.MjData(model)
    with np.load(folder/'world.npz') as data:
        q, fill, fields, h, z, dep, force = [data[k] for k in ('qpos', 'dose', 'fields', 'loose', 'initial_height',
                                                             'depth', 'tool_forces')]
    start = stage.get('turn', stage['approach_tamper']) if short else 0
    with mj.Renderer(model, height=720, width=900 if short else 1280) as renderer:
        view = SurfaceView(renderer)

        def frame(t):
            d.qpos[:] = q[t]
            mj.mj_forward(model, d)
            if t >= stage['press']:
                surface = FLOOR+np.minimum(h, (z-FLOOR-dep[t])[ZONE])
            else:
                surface = fields[t//100]
            view.set(model, surface, fill[t-1] if t else 0., t)
            if 'turn' in stage and t >= stage['turn']:
                angle = held_camera(t, stage, q[t])
            elif t < stage['lower']:
                angle = camera(t, stage, q[t])
            elif t < stage['approach_tamper']:
                angle = (295, -30, .98, [.35, .065, .905])
            elif t < stage['descend']+450:
                angle = (298, -31, 1.04, [.34, .002, .976])
            elif t < stage['carry']:
                angle = (183, -12, .39, [.423, -.068, .832])
            elif t < stage['vertical']+600:
                angle = (191, -22, .58, [.39, 0., .878])
            elif t < stage['clear']+300:
                angle = (207, -11, .26, [*q[t, 53:55], q[t, 55]-RISE+.046])
            elif t < stage['back']:
                angle = (191, -22, .58, [.39, 0., .878])
            elif t < stage['retreat']+600:
                angle = (185, -26, .49, [.394, -.015, .848])
            else:
                angle = (225, -62, .31, [.395, .015, .774])
            image = Image.fromarray(shot(view, d, *angle))
            if short:
                panel = section(d, surface, force[t, 2, 2], 720)
                image = Image.fromarray(np.hstack((np.asarray(image), np.asarray(panel))))
            return image

        if short:
            for i in (report['first_ms'], report['peak_ms'], len(q)-1):
                with (folder/f'press_{i}.jpg').open('xb') as f:
                    frame(i).save(f, format='JPEG', quality=96)
        encode(output, (frame(i) for i in range(start, len(q), 1000//FPS)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--short', action='store_true')
    args = p.parse_args()
    render(args.folder, args.short)
