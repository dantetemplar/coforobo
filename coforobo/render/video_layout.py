"""Shared replay composition. All panels use the same physical instant."""
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from coforobo.perception.head_camera import EYES
from coforobo.world.robot import RISE, ROBOT

INK = '#0c141d'
PANEL = '#142331'
WHITE = '#f2f6fa'
TEAL = '#54e3bf'
GOLD = '#ffbf63'
DIM = '#a4b9cc'
CORAL = '#ff827a'
GRID = '#324757'
WIDTH, HEIGHT = 1600, 900
MAIN, GAP = 960, 6
SIDE = WIDTH - MAIN - GAP
FINGERS = ('Thumb', 'Middle', 'Index')
FINGER_COLORS = (TEAL, '#79baff', CORAL)
HAND_WIDTH = 216
TOUCH_LABEL = '#c1c5ca'
TOUCH_ZERO = '#939ba4'
# Display anchors in newtons, not safety limits. Fixed across hands and frames.
TOUCH_SCALE = (
    (0., (66, 72, 79)),
    (1., (72, 190, 255)),
    (4., (52, 228, 126)),
    (7., (255, 216, 55)),
    (11., (255, 73, 65)),
)
SHOW_CHARTS = False  # Replay diagnostics only; leave standalone study figures unchanged.


@lru_cache(maxsize=32)
def font(size, bold):
    weight = 'Bold' if bold else 'Regular'
    for path in [f'/usr/share/fonts/google-noto/NotoSans-{weight}.ttf',
                 f'/usr/share/fonts/truetype/dejavu/DejaVuSans{"-Bold" if bold else ""}.ttf',
                 f'/usr/share/fonts/liberation-sans/LiberationSans-{weight}.ttf']:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError('Install Noto Sans, Liberation Sans or DejaVu Sans')


def label(draw, x, y, text, size=20, color=WHITE, bold=False, align='lm'):
    draw.text((x, y), text, fill=color, font=font(size, bold), anchor=align)


def replay_renderer(model, height=HEIGHT):
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, MAIN)
    return mj.Renderer(model, height=height, width=MAIN)


def shot(renderer, data, azimuth, elevation, distance, look):
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = look
    cam.lookat[2] += RISE
    renderer.update_scene(data, camera=cam)
    return renderer.render()


def paste_stereo(panel, pair, top, bottom):
    """Fit both full RGB frames side by side, preserving camera order and aspect."""
    half = panel.width//2
    for direction, rgb in zip((-1, 1), pair, strict=True):
        h, w = rgb.shape[:2]
        scale = min((half-28)/w, (bottom-top)/h)
        size = round(w*scale), round(h*scale)
        x = half-6-size[0] if direction == -1 else half+6
        y = top + (bottom-top-size[1])//2
        panel.paste(Image.fromarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)), (x, y))


def crop_view(rgb, height, *, width=SIDE, down=0):
    """Fill a viewport without stretching the image."""
    h, w = rgb.shape[:2]
    scale = min(w / width, h / height)
    cw, ch = round(scale * width), round(scale * height)
    x, y = (w-cw)//2, min(h-ch, (h-ch)//2 + down)
    return Image.fromarray(cv2.resize(rgb[y:y+ch, x:x+cw], (width, height), interpolation=cv2.INTER_AREA))


def touch_color(force):
    """Interpolate the same force scale for individual cells and finger bars."""
    if force <= 0:
        return TOUCH_SCALE[0][1]
    for (low, start), (high, end) in zip(TOUCH_SCALE, TOUCH_SCALE[1:]):
        if force <= high:
            t = (force-low)/(high-low)
            return tuple(round(a+(b-a)*t) for a, b in zip(start, end))
    return TOUCH_SCALE[-1][1]


def force_label(draw, x, y, force, *, total=False, align='rm'):
    """Use a wider range for the hand total and keep faint contacts legible."""
    value = f'{force:.1f}'
    scaled = force/4 if total else force
    color = TOUCH_ZERO if value == '0.0' else touch_color(max(1., scaled))
    label(draw, x, y, value+' N' if total else value, 16 if total else 14, color, True, align)


def pressure_map(draw, left, hand):
    """Draw one hand: three seven-cell fingers and a twelve-cell palm."""
    for j, title in enumerate((*FINGERS, 'Palm')):
        x = left+30+j*52
        label(draw, x, 55, title, 12, TOUCH_LABEL, align='mm')
        group = hand[j*7:(j+1)*7] if j < 3 else hand[21:]
        for k, force in enumerate(group):
            if j == 3:
                dx, dy = (k//4-1)*15 + (k%2)*7-3, 83+(k%4//2)*10
            else:
                dx, dy = [(-6, 105), (6, 105), (-6, 93), (6, 93), (0, 69), (-6, 81), (6, 81)][k]
            r = 3 if j == 3 else 5
            draw.ellipse((x+dx-r, dy-r, x+dx+r, dy+r), fill=touch_color(force))
        force_label(draw, x, 124, group.sum(), align='mm')


def touch_overlay(view, log, i, ms, cells):
    """Use recorded taxels when available; never infer a map from finger totals."""
    draw = ImageDraw.Draw(view, 'RGBA')
    if cells is not None:
        hands = cells[max(0, ms-19):ms+1].mean(axis=0)
    else:
        hands = (log['grip_n'][i] if 'grip_n' in log else None, [log['pad_n'][i]])
    for side, values in enumerate(hands):
        if values is None:
            continue
        left = view.width-HAND_WIDTH-12 if side else 12
        bottom = 140 if cells is not None else 51+24*len(values)
        draw.rounded_rectangle((left, 12, left+HAND_WIDTH, bottom), 10, fill=(12, 20, 29, 216))
        label(draw, left+12, 31, 'Right' if side else 'Left', 16, WHITE, True)
        force_label(draw, left+HAND_WIDTH-12, 31, np.sum(values), total=True)
        if cells is not None:
            pressure_map(draw, left, values)
            continue
        for j, value in enumerate(values):
            y = 55+24*j
            label(draw, left+12, y, 'Index' if side else FINGERS[j], 14, TOUCH_LABEL)
            draw.rounded_rectangle((left+75, y-4, left+154, y+4), 4, fill=touch_color(0))
            width = round(79*np.clip(value/24, 0, 1))
            if width:
                draw.rounded_rectangle((left+75, y-4, left+75+width, y+4), min(4, width//2),
                                       fill=touch_color(value))
            force_label(draw, left+HAND_WIDTH-12, y, value)


def trace(draw, bounds, lines, start, end, ymax, *, tick, threshold=None, cursor=None):
    left, top, right, bottom = bounds

    def x(time):
        return round(left+(right-left)*(time-start)/(end-start))

    def y(level):
        return round(bottom-(bottom-top)*level/ymax)

    for t in range(start, end+1, tick):
        draw.line((x(t), top, x(t), bottom), fill=GRID)
        label(draw, x(t), bottom+21, f'{t} s', 15, DIM, align='mm')
    for value in np.linspace(0, ymax, 5):
        draw.line((left, y(value), right, y(value)), fill=GRID)
        label(draw, left-12, y(value), f'{value:g}', 15, DIM, align='rm')
    if threshold is not None:
        for p in range(left, right, 16):
            draw.line((p, y(threshold), min(p+9, right), y(threshold)), fill=GOLD, width=2)
    for values, color in lines:
        # Reading i represents the interval ending at (i+1)/50 seconds.
        first = max(0, start*50-1)
        last = min(len(values), end*50, cursor+1 if cursor is not None else len(values))
        xy = [(x((i+1)/50), y(values[i])) for i in range(first, last)]
        if len(xy) > 1:
            draw.line(xy, fill=color, width=3)
        if cursor is not None and xy:
            u, v = xy[-1]
            draw.ellipse((u-5, v-5, u+5, v+5), fill=color)


def load_chart(ms, height, lines):
    """Show only completed load windows, and only around seating and release."""
    if not 11000 <= ms < 21400:
        return None
    image = Image.new('RGB', (SIDE, height), PANEL)
    draw = ImageDraw.Draw(image)
    label(draw, 24, 32, 'Fork load (N)  /  20 ms', 21, WHITE, True)
    label(draw, SIDE-24, 32, '12 N limit', 17, GOLD, True, 'rm')
    cursor = ms//20-1
    ymax = 16
    for j, (name, values, color) in enumerate(lines):
        label(draw, 24+j*300, 73, f'{name}   {values[cursor]:.2f} N', 18, color, True)
        ymax = max(ymax, 4*np.ceil(values[:cursor+1].max()/4))
    trace(draw, (52, 112, SIDE-38, height-47), [(v, c) for _, v, c in lines],
          11, 21, ymax, tick=2, threshold=12, cursor=cursor)
    return image


def contact_chart(log, ms, height):
    """Show contact history between events, sampled at the chart's 50 Hz cadence."""
    stride = max(1, round(.020 / float(log['dt'])))
    cursor = ms//20-1
    stop = (cursor+1)*stride
    series = []
    if 'grip_n' in log:
        grip = np.asarray(log['grip_n'][stride-1:stop:stride]).reshape(-1, 3)
        for j, color in enumerate(FINGER_COLORS):
            series.append(('Left '+FINGERS[j].lower(), grip[:, j], color))
    series.append(('Right index', log['pad_n'][stride-1:stop:stride], GOLD))
    image = Image.new('RGB', (SIDE, height), PANEL)
    draw = ImageDraw.Draw(image)
    label(draw, 24, 32, 'Contact force (N)', 21, WHITE, True)
    for j, (name, _, color) in enumerate(series):
        label(draw, 24+j*150, 73, name, 17, color, True)
    duration = len(log['pad_n'])*float(log['dt'])
    end = max(5, 5*int(np.ceil(duration/5)))
    trace(draw, (52, 112, SIDE-38, height-47), [(v, c) for _, v, c in series],
          0, end, 24 if 'grip_n' in log else 4, tick=5, cursor=cursor)
    return image


def inset_box(height):
    """Anchor the close-up over the robot's waist in the main view."""
    margin, width, inset_height = 22, 380, 304
    right, bottom = MAIN-margin, height-margin
    return right-width, bottom-inset_height, right, bottom


def compose(renderer, data, log, i, ms, *, slow=False, event=None, cells=None):
    """Keep the head view and close-up fixed, even with no event panel."""
    height = renderer.height
    view_height = height//2
    slot = height-view_height-GAP
    canvas = Image.new('RGB', (WIDTH, height), INK)
    camera = (304, -29, 1.34, [.29, .105, 1.063]) if ROBOT == 'h2' else (306, -31, 1.10, [.29, .105, .965])
    canvas.paste(Image.fromarray(shot(renderer, data, *camera)), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((22, 22, 251, 76), 11, fill=INK)
    label(draw, 42, 48, f'{ms/1000:05.2f} s', 24, WHITE, True)
    draw.line((152, 36, 152, 62), fill=GRID, width=2)
    label(draw, 201, 48, 'x0.25' if slow else 'x1', 21, GOLD if slow else TEAL, True, 'mm')

    left, top, right, bottom = inset_box(height)
    f = np.clip((log['basket_xyz'][i, 1]-.05)/.205, 0., 1.)
    look = [.31+.06*f, -.01+.23*f, log['basket_xyz'][i, 2]-RISE+.046]
    closeup = shot(renderer, data, 260+11*f, -19+5*f, .49, look)
    detail = crop_view(closeup, bottom-top, width=right-left)
    mask = Image.new('L', detail.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, detail.width-1, detail.height-1), 10, fill=255)
    draw.rounded_rectangle((left-3, top-3, right+2, bottom+2), 13, fill=INK)
    canvas.paste(detail, (left, top), mask)

    panel = event(ms, slot) if event else None
    if panel is None and SHOW_CHARTS:
        panel = contact_chart(log, ms, slot)
    # Policy RGB is sparse (up to 1.2 s between samples). Render the actual
    # head mount at this pose instead of freezing or anticipating a sample.
    if ROBOT == 'h2':
        renderer.update_scene(data, camera=EYES[0])
        # In the pre-grasped grinding trials the head stays upright.
        down = height//12 if 'grip_n' in log else height//4
        view = crop_view(renderer.render(), view_height, down=down)
    else:
        # The original G1 reference has no mounted stereo cameras.
        view = crop_view(shot(renderer, data, 320, -46, .72, [.355, .048, .87]), view_height)
    touch_overlay(view, log, i, ms, cells)
    canvas.paste(view, (MAIN+GAP, 0))
    if panel is not None:
        canvas.paste(panel, (MAIN+GAP, view_height+GAP))
    return canvas
