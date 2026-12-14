"""Render the 66 pressure channels alongside recorded motion, without interpolation."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.night.audit_stream import events, read_log, setup
from coforobo.night.audit_warp import check as check_warp
from coforobo.render.stream_video import encode, render_frame
from coforobo.render.video_layout import CORAL, TEAL, replay_renderer
from experiments.feedback.tactile_trial import FOLDER


def native_recording(folder):
    log = read_log(folder/'00_push_touch.episode.npz')
    events(log)
    with np.load(folder/'00_push_touch.hand.npz') as tactile, np.load(folder/'00_push_control.hand.npz') as ctrl:
        if not tactile['tactile'].item() or ctrl['tactile'].item():
            raise ValueError('Expected feedback and control in that order')
        np.testing.assert_array_equal(tactile['normal'][:, 0], log['fork_n'])
        np.testing.assert_array_equal(tactile['normal'][:, 1], log['pad_n'])
        cells = tactile['cells_N']
        forces = [np.linalg.norm(d['vectors'][:, 0].reshape(-1, 20, 3).mean(axis=1), axis=1)
                  for d in (ctrl, tactile)]
    with np.load(folder/'00_push_control.episode.npz') as control:
        for key in ('truth', 'disturbance'):
            np.testing.assert_array_equal(log[key], control[key])
    return log, cells, forces, 1


def warp_recording(folder):
    log = read_log(folder/'touch.npz')
    check_warp(log)
    with np.load(folder/'early.npz') as baseline:
        for key in ('scene', 'disturbance'):
            np.testing.assert_array_equal(log[key], baseline[key])
        forces = [baseline['fork_n'], log['fork_n']]
    with np.load(folder/'touch.hand.npz') as hand_trace:
        cells = hand_trace['cells_N']
    log['truth'] = log['scene']
    return log, cells, forces, 20


def render_touch(log, cells, loads, output, preview):
    model = setup(log)
    data = mj.MjData(model)
    output.parent.mkdir(exist_ok=True, parents=True)
    with replay_renderer(model) as renderer:
        def frame(ms):
            return render_frame(renderer, model, data, log, ms, loads=loads, cells=cells)

        frame(15440).save(output.with_suffix('.jpg'), quality=94)
        if not preview:
            encode(output, (frame(ms) for ms in range(0, len(cells), 40)))


def render(folder, output, preview, *, warp=False):
    read = warp_recording if warp else native_recording
    log, cells, forces, stride = read(folder)
    poses = log['qpos_before' if warp else 'qpos']
    if len(cells) != len(poses)*stride or any(len(f)*20 != len(cells) for f in forces):
        raise ValueError('Requires complete paired traces')
    loads = [('No feedback', forces[0], CORAL), ('With touch', forces[1], TEAL)]
    render_touch(log, cells, loads, output, preview)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--warp', action='store_true')
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    directory = args.folder or (FOLDER.parent/'94126_00' if args.warp else FOLDER)
    render(directory, args.output or directory/'touch.mp4', args.preview, warp=args.warp)
