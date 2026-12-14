"""One 25 fps external replay of recorded states, no retiming, labels or retries."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.render.stream_video import encode, FPS
from coforobo.render.video_layout import RISE, shot
from experiments.common.audit_cell import digest, restore_domain
from experiments.common.cell_view import SurfaceView


def camera(i, stages, q):
    if i < 1600:
        return 304, -29, 1.33, [.29, .094, 1.063]
    if i < stages['insert']:
        return 171, -18, .4, [.341, .002, .855]
    if i < stages['seat']-1700:
        return 291, -33, .91, [.35, .154, .948]
    if i < stages['withdraw']+500:
        return 304, -18, .64, [.385, .245, .97]
    if i < stages.get('distribute', stages['lower'])-400:
        return 292, -30, 1.05, [.35, .154, .948]
    if i < stages['approach_tamper']:
        return 218, -54, .31, [.378, .047, q[55]-RISE]
    if i < stages['grip_tamper']-500:
        return 293, -33, .99, [.379, -.009, .913]
    if i < stages['center']:
        return 195, -18, .39, [.396, -.044, .848]
    if i < stages['vertical']+600:
        return 192, -23, .47, [.38, -.01, .878]
    if i < stages['clear']:
        return 196, -14, .25, [*q[53:55], .818]
    if i < stages['park']:
        return 192, -23, .47, [.38, -.01, .878]
    return 183, -29, .51, [.39, -.015, .836]


def render(folder, output):
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    info = json.loads((folder/'result.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    domain = restore_domain(info)
    if domain.pulse or audit['inputs']['world.npz'] != digest(folder/'world.npz'):
        raise ValueError('Expected audited ordinary run')
    model, _ = domain.build()
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    d = mj.MjData(model)
    with np.load(folder/'world.npz') as w:
        q, dose, fields = w['qpos'], w['dose'], w['fields']
    with mj.Renderer(model, height=720, width=1280) as renderer:
        view = SurfaceView(renderer)

        def frame(i):
            d.qpos[:] = q[i]
            mj.mj_forward(model, d)
            view.set(model, fields[i//100], dose[i-1] if i else 0., i)
            return Image.fromarray(shot(view, d, *camera(i, info['stages'], q[i])))

        encode(output, (frame(i) for i in range(0, len(q), 1000//FPS)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    render(args.folder, args.output)
