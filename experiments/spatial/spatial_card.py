"""Matched physical TCP differences in a separate diagnostic graphic, not a sensor overlay."""
import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

from coforobo.render.video_layout import font
from experiments.spatial.spatial_review import routes, distance, corrections, BLOCKS


def draw_card(root, output=None):
    p = root/'pilot/episode'
    meta = json.loads((p/'initial.json').read_text())
    b = root.parent/'hold_01'/('s'+str(meta['domain']['seed']))
    base = routes(b, json.loads((b/'initial.json').read_text()))
    live = routes(p, meta)
    frames = {}
    with av.open(str(p/'cycle.mp4')) as movie:
        pts = []
        indices = {int(round((meta['stages'][stage]+span/2)/40)): stage for stage, span in
                   zip(BLOCKS, (1600, 2400, 1500), strict=True)}
        for j, frame in enumerate(movie.decode(video=0)):
            pts.append(float(frame.time))
            if j in indices:
                frames[indices[j]] = frame.to_image().resize((448, 252), Image.Resampling.LANCZOS)
        n = json.loads((p/'result.json').read_text())['samples']
        np.testing.assert_allclose(pts, np.arange((n+39)//40)/25)
    page = Image.new('RGB', (1488, 844), '#0e1722')
    canvas = ImageDraw.Draw(page)
    white, grey, cyan, gold = '#eef5fa', '#9eb3c6', '#66e4cd', '#ffc475'

    def label(x, y, msg, px, color=white, bold=False):
        canvas.text((x, y), msg, fill=color, font=font(px, bold), anchor='lm')

    label(36, 44, 'Как Astra изменила движения H2', 34, bold=True)
    label(36, 91, 'Одинаковая начальная сцена 831091. Отличия от IK по фактическим положениям кистей.', 21, grey)
    for i, (k, name) in enumerate(zip(BLOCKS, ('Подход к рожку', 'Подход к темперу', 'Перенос темпера'), strict=True)):
        x = 36+484*i
        label(x, 142, name, 25, bold=True)
        page.paste(frames[k], (x, 171))
        pos, angle = distance(base[k], live[k])
        for relative, unit, data, color, scale in [(0, 'мм', pos, cyan, 20.), (103, '°', angle, gold, 3.)]:
            y = 518+relative
            canvas.line((x, y, x+448, y), '#495e72', width=2)
            canvas.line([(x+j*4.48, y-val*72/scale) for j, val in enumerate(data)], color, width=4)
            label(x, y+20, f'Макс. {max(data):.2f} {unit}', 19, color)
        label(x, 680, f'0 – {BLOCKS[k][1]/1000:.1f} с', 17, grey)
    canvas.line((36, 716, 1452, 716), '#495e72', width=2)
    correction = next(c for c in corrections(p.parent) if c['stage'] == 'press')
    a, z = correction['before'], correction['after']
    label(36, 765, 'Коррекция перед нажимом', 24, bold=True)
    label(497, 765, f'Смещение: с {a[0]:.2f} до {z[0]:.2f} мм', 23, cyan)
    label(1020, 765, f'Наклон: с {a[1]:.2f}° до {z[1]:.2f}°', 23, gold)
    label(36, 811, 'Графики — разность двух траекторий, а не ошибка управления. Внизу — ошибка относительно корзины.', 17, grey)
    with (output or root/'comparison.jpg').open('xb') as f:
        page.save(f, format='JPEG', quality=96)
    print(len(pts), 'frames at 25 fps')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    draw_card(args.root, args.output)
