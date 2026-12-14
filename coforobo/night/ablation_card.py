"""Illustrate the GRU-only counterfactual using archived input frames and motor predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from coforobo.night.night_shift import NIGHT
from coforobo.render.stream_video import DIM, GOLD, INK, PANEL, TEAL, WHITE, label


def chart(draw, data, top, caption, ymax, times):
    start, stop = 1200, 3600
    bottom = top + 110

    def px(t):
        return 985 + int(527 * (t-start)/(stop-start))

    def py(value):
        return bottom - round(110*value/ymax)

    label(draw, 939, top-42, caption, 20, WHITE, True)
    for t in range(start, stop+1, 600):
        draw.line((px(t), top, px(t), bottom), fill='#324757')
        label(draw, px(t), bottom+19, f'{t/1000:.1f} с', 15, DIM, align='mm')
    for value in (0, ymax/2, ymax):
        draw.line((px(start), py(value), px(stop), py(value)), fill='#324757')
        label(draw, px(start)-10, py(value), f'{value:g}', 15, DIM, align='rm')
    for t, color in zip(times, (GOLD, TEAL)):
        draw.line((px(t), top-6, px(t), bottom), fill=color, width=2)
    for vector, step, color in data:
        points = []
        for i in range(start, min(stop+1, len(vector)*step), step):
            value = py(vector[i//step])
            points.append((px(i), value))
            if step > 1:
                points.append((px(min(stop, i+step)), value))
        if len(points) > 1:
            draw.line(points, fill=color, width=3)


def card(path):
    row = json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as file:
        arrays = dict(file)
    live, sham = row['live'], row['sham']
    push = int(live['push'][0])
    if live['active_ms'] is None or 'failure' in live or 'failure' not in sham or sham['active_ms'] is not None:
        raise ValueError('This explanatory layout needs a live recovery and a failed static substitution')
    # The first scan is at 1200 ms in the recorded experiment. Confirm the
    # alignment of the sampled inputs with the gate history, not simulator truth.
    for name in ('live', 'sham'):
        frames = arrays[name+'_used']
        onset = np.flatnonzero(arrays[name+'_stream_locked'])
        if not len(onset) or onset[0] - len(frames) != 12:
            raise ValueError('Expected 10 Hz residual frames after the initial DINO scan')
    time = live['active_ms']
    idx = time//100 - 12
    if idx >= min(len(arrays['live_used']), len(arrays['sham_used'])):
        raise ValueError('Missing evidence frame')
    image = Image.new('RGB', (1600, 940), INK)
    draw = ImageDraw.Draw(image)
    label(draw, 50, 44, 'COFOROBO    /    UNITREE H2    /    MUJOCO', 20, TEAL, True)
    label(draw, 1550, 44, f"SEED {row['seed']}   /   СЦЕНА {row['index']+1:02d}", 17, DIM, align='rm')
    label(draw, 50, 108, 'Что меняют новые стереокадры?', 42, WHITE, True)
    label(draw, 50, 166, f"Один и тот же толчок в {push/1000:.3f} с. Смещение рожка — {live['shift_mm']:.2f} мм. "
          'Подмена касается только входа GRU.', 22, DIM)
    for left, prefix, title, outcome, color in [(46, 'live', 'Текущие кадры', 'Полный цикл', TEAL),
                                                (471, 'sham', 'Кадры без толчка', 'Цикл не завершён', GOLD)]:
        draw.rounded_rectangle((left, 217, left+400, 813), radius=18, fill=PANEL)
        label(draw, left+28, 261, title, 23, color, True)
        label(draw, left+28, 309, f'Вход GRU в {time/1000:.2f} с', 18, DIM)
        for k, side in enumerate(('L', 'R')):
            x, y = left+82, 342+k*199
            pair = arrays[prefix+'_used'][idx, k]
            tile = Image.fromarray(pair).resize((234, 187), Image.Resampling.BILINEAR)
            image.paste(tile, (x, y))
            label(draw, x-38, y+92, side, 17, DIM, True, 'mm')
        label(draw, left+200, 768, outcome, 23, color, True, 'mm')
    draw.rounded_rectangle((897, 217, 1554, 813), radius=18, fill=PANEL)
    label(draw, 938, 264, f'Толчок   {push} мс', 20, GOLD, True)
    label(draw, 1498, 264, f'Коррекция   {time} мс', 20, TEAL, True, 'rm')
    live_signal = arrays['live_stream_confidence'][:12+len(arrays['live_used'])]
    sham_signal = arrays['sham_stream_confidence'][:12+len(arrays['sham_used'])]
    chart(draw, [(live_signal, 100, TEAL), (sham_signal, 100, GOLD)],
          370, 'Сигнал коррекции GRU', 1., (push, time))
    n = min(len(arrays['live_arm']), len(arrays['sham_arm']))
    delta = np.rad2deg(np.max(abs(arrays['live_arm'][:n]-arrays['sham_arm'][:n]), axis=1))
    chart(draw, [(delta, 1, WHITE)], 610, 'Разница команд левой руки, градусы',
          max(1., np.ceil(delta[:3601].max())), (push, time))
    label(draw, 50, 853, 'DINOv2 в обоих прогонах получает актуальные снимки. Общие первые кадры сняты до толчка.', 19, DIM)
    label(draw, 50, 892, 'Разница команд — максимальное абсолютное отклонение по семи суставам. Это не координаты предмета.', 19, DIM)
    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=NIGHT / 'ablation_stream_v1_4287/00.json')
    parser.add_argument('--output', type=Path, default=NIGHT / 'ablation.png')
    args = parser.parse_args()
    card(args.path).save(args.output)
