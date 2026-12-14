"""Visualize measured 50 Hz Warp states. No kinematic interpolation or synthetic contacts."""
import argparse
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw

from coforobo.night.audit_warp import NIGHT, check, compare, conditions, load
from coforobo.world.pickup import SCENE
from coforobo.render.stream_video import encode, render_frame
from coforobo.render.video_layout import CORAL, DIM, GOLD, INK, PANEL, TEAL, WHITE, label, replay_renderer, trace


def comparison_image(original, compliant):
    check(compliant)
    delta = compare(original, compliant)
    image = Image.new('RGB', (1600, 900), INK)
    draw = ImageDraw.Draw(image)
    label(draw, 52, 48, 'COFOROBO    /    UNITREE H2    /    WBC-MJLAB', 20, TEAL, True)
    label(draw, 52, 110, 'Fork load while holding the portafilter', 42, WHITE, True)
    label(draw, 52, 167, 'Same scene, no push. Only the wrist controller changes. Measurement window: 20 ms.', 22, DIM)
    draw.rounded_rectangle((47, 215, 1115, 780), 18, fill=PANEL)
    label(draw, 85, 266, 'Force (N)', 20, WHITE, True)
    label(draw, 299, 266, 'Baseline', 19, CORAL, True)
    label(draw, 480, 266, 'With relief', 19, TEAL, True)
    label(draw, 774, 266, '12 N limit', 19, GOLD, True)
    trace(draw, (110, 321, 1060, 704), [(original['fork_n'], CORAL), (compliant['fork_n'], TEAL)],
          11, 21, 16, tick=1, threshold=12)
    draw.rounded_rectangle((1140, 215, 1553, 780), 18, fill=PANEL)
    for i, (text, value, color) in enumerate([
        ('Baseline peak', f"{delta['initial']['peak']:.2f} N", CORAL),
        ('Peak with relief', f"{delta['compliant']['peak']:.2f} N", TEAL),
        ('Peak reduction', f"{delta['peak_reduction_pct']:.1f} %", WHITE),
        ('Windows above limit', f"{delta['initial']['samples_over']}  /  {delta['compliant']['samples_over']}", WHITE),
    ]):
        label(draw, 1185, 268+130*i, text, 20, DIM)
        label(draw, 1185, 318+130*i, value, 39, color, True)
    label(draw, 51, 841, 'The controller uses thumb joint deflection. Fork load is for evaluation only.', 20, DIM)
    return image


def render(log, output):
    check(log)
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.body('grinder').pos[:2] += conditions(log)[3:]
    data = mj.MjData(model)
    thumb = int(log['travel'].argmax()) // 2 * 2
    output.parent.mkdir(exist_ok=True, parents=True)
    with replay_renderer(model, height=960) as renderer:
        def frame(i):
            image = render_frame(renderer, model, data, log, (i+1)*20,
                                 loads=[('Measured', log['fork_n'], TEAL)])
            if i == thumb:
                image.save(output.with_suffix('.jpg'), quality=94)
            return image

        encode(output, (frame(i) for i in range(0, len(log['actions'])-1, 2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=NIGHT / 'warp_compliant_1.npz')
    parser.add_argument('--compare', type=Path, help='Draw force comparison instead of video')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    log = load(args.path)
    if args.compare:
        comparison_image(load(args.compare), log).save(args.output or NIGHT / 'fork_comparison.png')
    else:
        render(log, args.output or args.path.with_suffix('.mp4'))
