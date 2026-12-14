"""Documentation sheet: the H2 fisheye camera next to the retired pinhole one."""
import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from coforobo.perception.head_camera import EYES
from coforobo.world.pickup_bc import park
from experiments.perception import fisheye as fe
from experiments.common.bare import BareStation
from experiments.common.cell_data import pack, unpack
from experiments.common.cell_teacher import save
from experiments.common.cell_view import Eyes as Pinhole
from experiments.perception.fisheye_sight import REGION, WINDOWS
from experiments.stable.stable_sight import WINDOWS as OLD_WINDOWS, crop as old_crop


def label(image, text):
    bar = np.full((40, image.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def boxes(image, windows, region, scale):
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for x, stop, y, end in windows:
        cv2.rectangle(out, (x*scale, y*scale), (stop*scale, end*scale), (255, 230, 0), 2)
    cv2.rectangle(out, (region[1].start*scale, region[0].start*scale),
                  (region[1].stop*scale, region[0].stop*scale), (255, 0, 255), 2)
    return out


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
    old = Pinhole(m)
    try:
        pin = unpack(pack(old.frame(q, bed.surface(), 0., 0).rgb, cfg.noise, np.random.default_rng([seed, 2])))
    finally:
        old.close()
    new = np.hstack([boxes(b, WINDOWS, REGION, 3) for b in binned])
    retired = np.hstack([boxes(b, OLD_WINDOWS, (slice(32, 64), slice(0, 32)), 3) for b in old_crop(pin)])
    top = cv2.resize(full, (new.shape[1], int(full.shape[0]*new.shape[1]/full.shape[1])), interpolation=cv2.INTER_AREA)
    image = np.vstack([
        label(top, f'H2 left eye: whole {fe.WIDTH}x{fe.HEIGHT} fisheye sensor (scaled); red = 880x720 read-out'),
        label(new, 'actor input now: read-out 5x5-binned to 176x144 per eye (shown x3); yellow windows, magenta lamp CNN'),
        label(retired, 'retired: 544x448 pinhole (124 x 115 deg), same 176x144 crop (shown x3)')])
    cv2.imwrite(str(dest.with_suffix('.jpg')), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    o = fe.Optics()
    save(dest.with_suffix('.json'), dict(
        camera=fe.VERSION, spec=fe.SPEC, focal_px=fe.F, render_focal_px=fe.RENDER, centre=fe.CENTER.tolist(),
        achieved_fov_deg=[float(np.degrees(fe.WIDTH/fe.F)), float(np.degrees(fe.HEIGHT/fe.F))],
        readout=dict(x0=fe.ROI[0], y0=fe.ROI[1], width=fe.ROI[2], height=fe.ROI[3], binning=fe.BIN, output=fe.SHAPE),
        pinhole_render=[o.width, o.height], windows=WINDOWS, lamp_region=[REGION[0].start, REGION[1].start, 32],
        sensor=dict(full_well_e=fe.FULL_WELL, white_e=fe.WHITE, read_noise_e=fe.READ, adc_bits=12, gain=fe.GAIN,
                    mosaic='RGGB', demosaic='bilinear', compression=None), seed=seed,
        retired=dict(width=544, height=448, focal_px=143., fov_deg=[124.5, 114.9], projection='pinhole', jpeg=96),
        image=str(dest.with_suffix('.jpg'))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('--seed', type=int, default=17875000)
    args = p.parse_args()
    sheet(args.seed, args.dest)
