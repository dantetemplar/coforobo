"""Documentation sheet for the H2 fisheye sensor (h2-fisheye-1)."""
import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2.stereo import EYES

from coforobo.env.bare import BareStation
from coforobo.perception import fisheye as fe
from coforobo.policy.pickup_bc import park
from coforobo.util import save


def label(image, text):
    bar = np.full((40, image.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def sheet(seed, dest):
    cfg = BareStation.draw(seed)
    m, bed = cfg.build()
    q = park(m)
    q[m.joint('head_pitch_joint').qposadr.item()] = .82
    data = mj.MjData(m)
    data.qpos[:] = q
    mj.mj_forward(m, data)
    full = fe.full_frame(m, data, EYES[0], scale=.5, height=bed.surface())
    x0, y0, w, h = [v//2 for v in fe.ROI]
    cv2.rectangle(full, (x0, y0), (x0+w, y0+h), (255, 40, 40), 3)
    eyes = fe.Eyes(m)
    try:
        binned = eyes.frame(q, bed.surface(), 0., 0, cfg.noise, np.random.default_rng([seed, 1]))
    finally:
        eyes.close()
    top = cv2.resize(full, None, fx=1.0, fy=1.0, interpolation=cv2.INTER_AREA)
    paired = np.hstack([cv2.resize(b, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for b in binned])
    image = np.vstack([
        label(top, f'H2 left eye: whole {fe.WIDTH}x{fe.HEIGHT} sensor; red = {fe.ROI[2]}x{fe.ROI[3]} read-out'),
        label(paired, 'actor-side binned windows 176x144 per eye (legacy compatibility preview)')])
    cv2.imwrite(str(dest.with_suffix('.jpg')), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    save(dest.with_suffix('.json'), dict(camera=fe.VERSION, spec=fe.SPEC, focal_px=fe.F,
                                        render_focal_px=fe.RENDER, centre=fe.CENTER.tolist(),
                                        readout=dict(x0=fe.ROI[0], y0=fe.ROI[1], width=fe.ROI[2],
                                                     height=fe.ROI[3], binning=fe.BIN, output=fe.SHAPE),
                                        seed=seed, image=str(dest.with_suffix('.jpg'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('--seed', type=int, default=17875000)
    a = p.parse_args()
    sheet(a.seed, a.dest)
