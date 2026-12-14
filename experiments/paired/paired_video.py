"""Synchronized ×1 split-screen views of actual recorded trials. No repeat attempts."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import RISE, shot
from experiments.paired.paired_scene import station
from experiments.common.press_cell import Station
from experiments.common.push_video import Marker, Overview


def load(folder, stress):
    info = json.loads((folder/'results.json').read_text())
    records = []
    for i in range(2):
        if stress:
            row, = [r for r in info['rows'] if r['sign'] == 2*i-1 and r['mode'] == 'touch']
            env = station(info['seed'], info['route'])
            with np.load(folder/row['file']) as log:
                force = log['applied_N']
                events = [Marker('tool', info['start_ms'], info['duration_ms'], *force[:2])]
                q = log['qpos']
        else:
            row, = [r for r in info['cases'] if r['variant'] == 'live' and r['side'] == i]
            env = Station.from_record(row['domain'])
            with np.load(folder/f'{i}_live.npz') as log:
                q = log['qpos']
            events = []
        if not row['success']:
            raise ValueError('Not a successful comparison')
        m, _ = env.build()
        records.append((m, mj.MjData(m), q, events))
    if len(records[0][2]) != len(records[1][2]):
        raise ValueError('Use equal-duration trials')
    return records


def render(folder, dest, stress):
    if dest.exists() or dest.with_suffix('.partial.mp4').exists():
        raise FileExistsError(dest)
    records = load(folder, stress)
    renderers = [mj.Renderer(r[0], height=650, width=800) for r in records]
    try:
        def frame(t):
            images = []
            for (m, d, q, markers), renderer in zip(records, renderers, strict=True):
                d.qpos[:] = q[t]
                mj.mj_forward(m, d)
                if stress:
                    angle = (180, -46, .456, [.345, .005, 1.087-RISE])
                else:
                    angle = (189, -51, .625, [.344, .01, 1.123-RISE])
                view = Overview(renderer, markers, t) if markers else renderer
                images.append(shot(view, d, *angle))
            image = Image.fromarray(np.hstack(images))
            if t in (400, 4200, 4960, 6360, 7800):
                with dest.with_name(f'{dest.stem}_{t}.jpg').open('xb') as f:
                    image.save(f, format='JPEG', quality=95)
            return image
        encode(dest, (frame(t) for t in range(0, len(records[0][2]), 1000//FPS)))
    finally:
        for r in renderers:
            r.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--stress', action='store_true')
    args = parser.parse_args()
    render(args.folder, args.dest, args.stress)
