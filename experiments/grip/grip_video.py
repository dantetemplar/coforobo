"""A 1x matched comparison from two recorded short pickup simulations, not a full cycle."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.render.stream_video import encode
from coforobo.render.video_layout import CORAL, DIM, GOLD, INK, PANEL, TEAL, WHITE, label
from experiments.common.feedback_video import frame_times
from experiments.grip.grip_env import BANK, BEGIN, END, SCENE
from experiments.grip.grip_ppo import FOLDER


def render(folder, index, output):
    step = json.loads((folder/'config.json').read_text())['updates']
    logs = []
    for number in (0, step):
        tag = f'test_{number:04d}'
        row = json.loads((folder/(tag+'.json')).read_text())['rows'][index]
        with np.load(folder/f'{tag}_{index:03d}.npz') as data:
            logs.append((row, dict(data)))
    case = logs[0][0]['case']
    if case != logs[1][0]['case'] or not np.array_equal(logs[0][1]['qpos'][0], logs[1][1]['qpos'][0]):
        raise ValueError('Different initial conditions')
    if output.exists() or output.with_suffix('.jpg').exists():
        raise FileExistsError(output)
    m = mj.MjModel.from_xml_path(str(SCENE))
    with np.load(BANK/case['source']/'world.npz') as source:
        m.body('grinder').pos[:2] += source['grinder_xy']
    d = mj.MjData(m)
    m.vis.global_.offwidth = max(768, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(576, m.vis.global_.offheight)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 265., -18., .42
    with mj.Renderer(m, height=576, width=768) as renderer:
        def frame(i):
            canvas = Image.new('RGB', (1600, 900), INK)
            draw = ImageDraw.Draw(canvas)
            label(draw, 28, 38, f'Захват H2   /   проверка № {index:02d}   /   3 секунды симуляции', 27, WHITE, True)
            label(draw, 1564, 38, f'{i/1000:.2f} с   ×1', 23, TEAL, True, 'rm')
            label(draw, 28, 87, f'Рожок {case["grams"]:.0f} г     ·     Трение {case["friction"]:.2f}', 20, DIM)
            if i >= case['impulse_ms'] and any(case['force_n']):
                label(draw, 1564, 87, f'Толчок: {np.linalg.norm(case["force_n"]):.1f} Н на {case["duration_ms"]} мс',
                      21, GOLD, True, 'rm')
            for k, (row, log) in enumerate(logs):
                x = 24+784*k
                label(draw, x+8, 139, ('Без поправок', 'PPO: запястье и пальцы')[k], 23, (WHITE, TEAL)[k], True)
                j = min(i, len(log['ctrl'])-1)
                if j == i:
                    d.qpos[:] = log['qpos'][i]
                    mj.mj_forward(m, d)
                    cam.lookat[:] = d.geom('handle').xpos+[.045, .035, .035]
                    renderer.update_scene(d, camera=cam)
                    canvas.paste(Image.fromarray(renderer.render()), (x, 176))
                else:
                    draw.rectangle((x, 176, x+768, 752), fill=PANEL)
                    label(draw, x+384, 460, 'Попытка остановлена', 28, CORAL, True, 'mm')
                height, tilt, _, _, slip = log['measurements'][j]
                load = log['measurements'][max(0, j-39):j+1, 3].mean()
                label(draw, x+8, 795, f'Подъём {height*1000:.1f} мм   ·   Наклон {tilt:.1f}°   ·   Сдвиг в кисти {slip:.2f} мм',
                      20, WHITE)
                label(draw, x+8, 852, f'Контакт кисти: {load:.1f} Н', 22, GOLD)
                if j != i or i+40 >= END-BEGIN:
                    label(draw, x+750, 852, 'Удержан' if row['success'] else 'Не зачтено', 22,
                          TEAL if row['success'] else CORAL, True, 'rm')
            return canvas
        frame(END-BEGIN-40).save(output.with_suffix('.jpg'), quality=94)
        encode(output, (frame(i) for i in frame_times(END-BEGIN)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    p.add_argument('--index', type=int, default=0, choices=range(52))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    render(args.folder, args.index, args.output)
