"""Three recorded WBC-Mjlab states from the 9741/03 diagnostic, not a new trial."""
import argparse
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw

from coforobo.night.audit_warp import load
from coforobo.render.grind_video import shot
from coforobo.night.guard_check import ARCHIVE, BASE, inspect_trials
from coforobo.world.pickup import SCENE
from coforobo.render.stream_video import GOLD, INK, PANEL, TEAL, WHITE, DIM, label
from coforobo.render.warp_video import CORAL


def draw_card():
    stopped, lift = inspect_trials(ARCHIVE)
    original = load(BASE / '03_push_dino.partial.npz')
    alarm = load(ARCHIVE / '03_push_dino.partial.npz')
    control = load(ARCHIVE / '03_push_stream_v1.npz')
    peak = int(original['fork_n'].argmax())
    entries = [
        (original, peak+1, 260, -16, .34, [.36, .22, .85], CORAL, 'DINO · без проверки кисти',
         f"{original['fork_n'][peak]:.2f} Н", 'Пик на вилке за окно 20 мс'),
        (alarm, -1, 260, -20, .37, [.31, -.01, .81], GOLD, 'DINO · проверка кисти',
         f"Стоп в {stopped['end_ms']/1000:.2f} с", 'Рожок остался на коврике'),
        (control, -1, 260, -20, .37, [.31, -.01, .93], TEAL, 'DINO + GRU · проверка кисти',
         f"+{lift['lift_mm']:.1f} мм", 'Подъём, не полный цикл'),
    ]
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.body('grinder').pos[:2] += control['scene'][3:]
    data = mj.MjData(model)
    image = Image.new('RGB', (1600, 900), INK)
    draw = ImageDraw.Draw(image)
    label(draw, 42, 48, 'COFOROBO    /    UNITREE H2    /    WBC-MJLAB    /    9741–03', 20, TEAL, True)
    label(draw, 42, 109, 'Что происходит при неравномерном захвате?', 42, WHITE, True)
    label(draw, 42, 166, 'Три симуляции с одинаковой исходной позой и толчком. На снимках — разные моменты записанных движений.', 22, DIM)
    with mj.Renderer(model, height=360, width=496) as renderer:
        for col, entry in enumerate(entries):
            log, index, az, el, distance, center, color, title, value, note = entry
            x = 36 + col*516
            draw.rounded_rectangle((x, 215, x+496, 772), 15, fill=PANEL)
            label(draw, x+20, 250, title, 23, WHITE, True)
            data.qpos[:] = log['qpos_before'][index]
            mj.mj_forward(model, data)
            image.paste(Image.fromarray(shot(renderer, data, az, el, distance, center)), (x, 284))
            frame = index % len(log['actions'])
            draw.rounded_rectangle((x+14, 299, x+128, 340), 8, fill=INK)
            label(draw, x+71, 320, f'{frame/50:.2f} с'.replace('.', ','), 18, WHITE, True, 'mm')
            label(draw, x+21, 686, value.replace('.', ','), 35, color, True)
            label(draw, x+21, 737, note, 21, DIM)
    label(draw, 42, 816, 'Условия проверки: отклонение двух суставов пальцев от заданных углов. Отказ прерывает только симуляцию.', 20, DIM)
    drift = lift['max_action_difference_rad']*1000
    label(draw, 42, 855, f'В повторе с GRU расхождение команд до {drift:.2f} мрад при допуске 1 мрад. Точная повторяемость не подтверждена.'.replace('.', ',', 1), 20, GOLD)
    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('out/guard_repeat.jpg'))
    args = parser.parse_args()
    draw_card().save(args.output, quality=95)
