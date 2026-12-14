"""Physical replay with a synchronized head camera and recorded stereo observations."""
import argparse
from pathlib import Path

import av
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.night.audit_stream import events, read_log, setup
from coforobo.render.grind_video import decorate
from coforobo.world.robot import OUT
from coforobo.render.video_layout import INK as INK  # also used by report cards
from coforobo.render.video_layout import (DIM, GOLD, GRID, PANEL, SHOW_CHARTS, SIDE, TEAL, WHITE, compose, label,
                          load_chart, paste_stereo, replay_renderer)

FPS = 25


def sparse_index(times, ms):
    index = np.searchsorted(times, ms, side='right') - 1
    if index < 0:
        raise ValueError('No stereo observation yet')
    return index


def slow_motion(ms, push):
    if push is None:
        return False
    begin = (push-180)//40*40
    return begin <= ms < begin+1000


def frame_times(duration, push):
    """Use 4x slow motion for the brief slide and reaction; retain physical timestamps."""
    ms = 0
    while ms < duration:
        slow = slow_motion(ms, push)
        yield ms, slow
        ms += 10 if slow else 40


def correction_chart(log, ms, height):
    """Display recorded policy samples, rather than confusing them with the live head view."""
    if not SHOW_CHARTS and 'rgb' not in log:
        return None
    image = Image.new('RGB', (SIDE, height), PANEL)
    draw = ImageDraw.Draw(image)
    tick = ms//100
    push = int(log['disturbance'][0]) if 'disturbance' in log else None
    if log['stream_active'][tick]:
        title, color = 'Grip target corrected', TEAL
    elif push is not None and ms >= push:
        title, color = 'Portafilter displaced', GOLD
    else:
        title, color = 'Locating the handle', WHITE
    label(draw, 24, 31, title, 21, color, True)
    top = 105
    if 'rgb' in log:
        k = sparse_index(log['image_ms'], ms)
        observed = log['image_ms'][k]
        label(draw, SIDE-24, 31, f'Stereo at {observed/1000:.2f} s', 17, DIM, align='rm')
        paste_stereo(image, log['rgb'][k], 58, 180 if SHOW_CHARTS else height-58)
        if not SHOW_CHARTS:
            return image
        top = 226
    label(draw, 24, top-26, 'Correction confidence', 17, DIM)
    bottom = height-25

    def x(time):
        return 25 + round((SIDE-50)*(time-1200)/3000)

    for y in (top, (top+bottom)//2, bottom):
        draw.line((25, y, SIDE-25, y), fill=GRID)
    if push is not None and ms >= push:
        draw.line((x(push), top, x(push), bottom), fill=GOLD, width=3)
    points = []
    for i in range(12, tick+1):
        if log['stream_locked'][i]:
            break
        p = log['stream_confidence'][i]
        points.append((x(i*100), bottom-round(p*(bottom-top))))
    if points:
        draw.line(points, fill=TEAL, width=4)
        u, v = points[-1]
        draw.ellipse((u-5, v-5, u+5, v+5), fill=TEAL)
        label(draw, SIDE-24, top-26, f'{p:.0%}', 18, TEAL, True, 'rm')
    return image


def render_frame(renderer, model, data, log, ms, slow=False, *, loads=(), cells=None):
    # Warp poses precede each 20 ms action; measurements follow it.
    if 'qpos_before' in log:
        pose = ms//20
        data.qpos[:] = log['qpos_before'][pose]
        i = max(0, pose-1)
    else:
        data.qpos[:] = log['qpos'][ms]
        i = ms
    decorate(model, log, i)
    mj.mj_forward(model, data)

    def event(time, height):
        if 1200 <= time < 4200 and 'stream_confidence' in log:
            return correction_chart(log, time, height)
        if SHOW_CHARTS and loads:
            return load_chart(time, height, loads)

    return compose(renderer, data, log, i, ms, slow=slow, event=event, cells=cells)


def encode(output, frames):
    temporary = output.with_suffix('.partial.mp4')
    with av.open(str(temporary), 'w') as movie:
        stream = movie.add_stream('libx264', rate=FPS)
        codec = stream.codec_context
        codec.thread_count = 2
        codec.options = {'crf': '17', 'preset': 'fast'}
        for i, frame in enumerate(frames):
            if i == 0:
                codec.width, codec.height = frame.size
                codec.pix_fmt = 'yuv420p'
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format='rgb24')))
        movie.mux(stream.encode())
    temporary.replace(output)
    print(output)


def render(path, output, preview=False, *, loads=(), poster=1):
    log = read_log(path)
    info = events(log)
    model = setup(log)
    data = mj.MjData(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    press = np.where(log['phase'] == 'push', log['travel'], -np.inf)
    instants = [info.get('push_ms', 1500)-50, (info['activated_ms'] or 2200)+100,
                5170, 6650, int(np.argmax(press)), len(log['ctrl'])-1]
    with replay_renderer(model) as renderer:
        sheet = Image.new('RGB', (1600, 1350))
        for i, ms in enumerate(instants):
            slow = slow_motion(ms, info.get('push_ms'))
            frame = render_frame(renderer, model, data, log, ms, slow, loads=loads)
            if i == poster:
                frame.save(output.with_suffix('.jpg'), quality=94)
            sheet.paste(frame.resize((800, 450), Image.Resampling.LANCZOS), (i%2*800, i//2*450))
        sheet.save(output.with_name(output.stem+'_sequence.jpg'), quality=94)
        if preview:
            return
        times = frame_times(len(log['ctrl']), info.get('push_ms'))
        encode(output, (render_frame(renderer, model, data, log, ms, slow, loads=loads) for ms, slow in times))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=OUT / 'night/demo_v1.npz')
    parser.add_argument('--output', type=Path, default=OUT / 'night/stream.mp4')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.path, args.output, args.preview)
