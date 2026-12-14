"""Show full recorded stereo frames alongside observable events."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from coforobo.night.audit_stream import read_log, setup
from experiments.common.appearance import before, check_exposures, grounds
from coforobo.render.stream_video import FPS, encode, sparse_index
from coforobo.render.video_layout import (CORAL, DIM, GOLD, PANEL, SIDE, TEAL, WHITE, compose, label,
                          paste_stereo, replay_renderer)
from experiments.common.barista import assess
from experiments.common.fusion import FOLDER
from experiments.common.push_video import Overview, markers


def frame_times(duration_ms):
    """Every 25 fps frame advances by exactly 40 ms of simulated time."""
    return range(0, duration_ms, 1000//FPS)


def observations(log, ms):
    """Use only the last *captured* pair, never a future frame or a new render."""
    k = sparse_index(log['image_ms'], ms)
    t = int(log['image_ms'][k])
    if 'motor_codes' in log:
        net = 'Transformer' if 'motor_query' in log else 'BC policy'
    elif 'station_vision' in log and log['station_vision'][t//100, 2] >= 0:
        net = 'DINOv2 refresh'
    elif t >= 1200 and not log['stream_locked'][t//100]:
        net = 'GRU'
    else:
        net = 'DINOv2'
    return t, net, log['rgb'][k]


def panel(log, report, ms, height):
    image = Image.new('RGB', (SIDE, height), PANEL)
    draw = ImageDraw.Draw(image)
    tick = ms//100
    warp = 'qpos_before' in log
    i = max(0, ms//20-1) if warp else ms
    a = report['adaptation']
    corrected = a['correction_ms'] is not None and ms >= a['correction_ms']
    slide = int(log['disturbance'][0]) if 'disturbance' in log else None
    motion = log.get('station_xy')
    moved = motion is not None and not np.array_equal(motion[i], motion[0])
    revised = 'station_vision' in log and log['station_vision'][tick, 3]
    if 'rgb' in log:
        t, net, views = observations(log, ms)
        source = 'Recorded stereo' if 'appearance' in log else 'Legacy stereo (no grounds)'
        label(draw, 22, 30, f'{net}  /  {source}', 20, WHITE, True)
        label(draw, SIDE-22, 30, f'{t/1000:.2f} s', 19, DIM, align='rm')
        paste_stereo(image, views, 58, 298)
        label(draw, 22, 318, 'Left and right cameras', 16, DIM)
    else:
        # Warp archives save capture times, not RGB. Never present renders as policy pixels.
        label(draw, 22, 40, 'H2  /  WBC-Mjlab', 23, WHITE, True)
        label(draw, 22, 112, f'Stereo pairs captured: {np.count_nonzero(log["image_ms"] <= ms)}', 22, DIM)
    label(draw, SIDE-22, 318, 'Above: reconstructed H2 view', 15, DIM, align='rm')
    dose = log['dose'][i]
    if dose >= 1.:
        title = 'Grinding complete' if log['fork_n'][i] > .25 else 'Returning with portafilter'
    elif dose > 0:
        title = f'Grinding  ·  {dose:.0%}'
    elif log['travel'][i] >= .004:
        title = 'Pressing the button'
    elif log['fork_n'][i] > .25:
        title = 'Portafilter on support'
    elif log['grip_n'][i].min() > .5:
        title = 'Portafilter in left hand'
    elif 'motor_codes' in log:
        title = 'Holding position' if log['waiting'][tick] else 'Approaching portafilter'
    elif log['stream_locked'][tick]:
        title = 'Grasping handle'
    elif corrected:
        title = 'Grasp trajectory corrected'
    elif slide is not None and ms >= slide:
        title = 'Portafilter displaced'
    else:
        title = 'Approaching portafilter'
    label(draw, 22, 365, title, 23, TEAL, True)
    alert = report['contact']['first_alert_ms']
    if alert is not None and ms >= alert:
        label(draw, 22, 408, 'Unexpected support contact · check required', 18, CORAL, True)
    elif 'motor_codes' in log:
        verb = 'HOLD' if log['waiting'][tick] else 'MOVE'
        policy = 'Transformer' if 'motor_query' in log else 'BC'
        if 'joint_delta_rad' in log:
            policy = 'Joint PPO' if np.any(log['joint_delta_rad']) else 'Transformer'
        if 'reflex_actions' in log:
            policy += ' + 500 Hz'
        elif 'grip_actions' in log:
            policy += ' + Grip PPO'
        status = f'{policy}: {verb}  /  P(hold) {log["hand_probability"][tick]:.2f}'
        if moved:
            status += f'  /  Station shift: {1000*np.linalg.norm(motion[i]-motion[0]):.1f} mm'
        label(draw, 22, 408, status, 18, GOLD)
    elif 'waiting' in log and log['waiting'][tick]:
        label(draw, 22, 408, 'Lift delayed: waiting for stable three-finger contact', 18, GOLD)
    elif 'waiting' in log and log['waiting'][:tick].any() and not moved and not revised:
        delay = int(log['waiting'][:tick].sum())*100
        label(draw, 22, 408, f'Grasp confirmed after a {delay} ms pause', 18, GOLD)
    elif revised:
        label(draw, 22, 408, 'Both arms adjusted using two stereo pairs', 18, GOLD)
    elif moved:
        shift = 1000*np.linalg.norm(motion[i]-motion[0])
        label(draw, 22, 408, f'Grinder displacement: {shift:.1f} mm', 18, GOLD)
    elif corrected and a.get('reaction_ms') is not None:
        label(draw, 22, 408, f'Correction started {a["reaction_ms"]} ms after displacement', 18, GOLD)
    elif corrected:
        label(draw, 22, 408, 'Correction without detected displacement', 18, GOLD)
    elif not log['stream_locked'][tick] and ms >= 1200:
        label(draw, 22, 408, 'Stereo grasp updates · 10 Hz', 18, DIM)
    return image


def render(folder, warp=False, preview=False, output=None):
    state, packet = [read_log(folder/(name+'.npz')) for name in ('world', 'telemetry')]
    if warp:
        state['truth'] = state['scene']
        if (folder/'stereo.npz').exists():
            state.update(read_log(folder/'stereo.npz'))
    check_exposures(state)
    push = state.get('disturbance')
    report = assess(state, state['truth'], push, vectors=state.get('force_vectors'))
    duration = len(state['dose'])*(20 if warp else 1)
    if not report['task_success'] or len(packet['touch']) != duration or not packet['enabled']:
        raise ValueError('Expected full, synchronized fusion telemetry')
    output = output or folder/'perception.mp4'
    if output.exists() or output.with_suffix('.jpg').exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError('Choose a new output path')
    output.parent.mkdir(exist_ok=True, parents=True)
    motion = state.get('station_xy')
    if motion is not None:
        from experiments.common.replay_sensors import scene
        model = setup(state, scene(moving=True))
    else:
        model = setup(state)
    data = mj.MjData(model)
    if motion is not None:
        origin = data.mocap_pos[0, :2].copy()-state['grinder_xy']
    events = markers(state)
    with replay_renderer(model) as renderer:
        def frame(ms):
            pose = ms//20 if warp else ms
            i = max(0, pose-1) if warp else pose
            data.qpos[:] = state['qpos_before' if warp else 'qpos'][pose]
            if motion is not None:
                data.mocap_pos[0, :2] = origin+motion[pose]
            grounds(model, before(state['dose'], pose))
            mj.mj_forward(model, data)
            overview = Overview(renderer, events, ms) if events else renderer
            return compose(overview, data, state, i, ms, cells=packet['touch'],
                           event=lambda time, h: panel(state, report, time, h))

        updated = np.flatnonzero(state['station_vision'][:, 3]) if 'station_vision' in state else []
        cover = int(updated[0])*100 if len(updated) else report['adaptation']['correction_ms'] or 15440
        if 'waiting' in state and state['waiting'].any() and push is None:
            cover = int(state['waiting'].argmax())*100
        if events:
            cover = min(p.start for p in events)
        frame(cover).save(output.with_suffix('.jpg'), quality=94)
        if not preview:
            encode(output, (frame(ms) for ms in frame_times(duration)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--warp', action='store_true')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    render(args.folder or FOLDER/('warp' if args.warp else 'study_34265/01_push_fusion'), args.warp, args.preview, args.output)
