"""Unitree H2 / H2 EDU binocular head camera, version h2-fisheye-1.

Published sensor table (H2 SDK Development Guide; matching seller listings):
2064x1552 global-shutter 12-bit RAW at 30 fps, 156 x 116 deg field of view,
1.53 mm focal length, F2.0, 60 mm stereo baseline, focus 0.4 m (0.15 m..inf).

Unitree publishes no intrinsics. A pinhole cannot cover 156 x 116 deg
on a 4:3 sensor. An equidistant fisheye r = f*theta fits both published
angles within 1 % (f = 761 px, i.e. ~2.0 um pixels at 1.53 mm). This is an
inferred lens model, not factory calibration.

The sensor is rendered physically from the live scene: a rotated pinhole
render (pixel density >= sensor density everywhere in the read-out window),
then an equidistant remap. Next: RGGB mosaic, photon shot and read noise,
12-bit ADC, bilinear demosaic, 5x5 linear binning and sRGB output. Only an
880x720 window is read out, an on-chip-ROI equivalent of cropping the full
frame. No compression (MIPI raw link to PC1). Frames exist every 1/30 s;
the 10 Hz actor consumes every third (the newest at delivery). Unread
frames do not affect the simulation and are not rendered.
"""
from __future__ import annotations

from typing import TypedDict

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2.stereo import EYES

from coforobo.rendering import SurfaceView


class CameraSpec(TypedDict):
    model: str
    width: int
    height: int
    fps: int
    raw_bits: int
    shutter: str
    hfov_deg: float
    vfov_deg: float
    focal_mm: float
    f_number: float
    baseline_m: float
    focus_m: float
    depth_of_field_m: list[float | None]
    projection: str
    source: str


VERSION = 'h2-fisheye-1'
SPEC: CameraSpec = dict(model='H2 / H2 EDU', width=2064, height=1552, fps=30, raw_bits=12, shutter='global',
            hfov_deg=156., vfov_deg=116., focal_mm=1.53, f_number=2., baseline_m=.060,
            focus_m=.4, depth_of_field_m=[.15, None], projection='equidistant (inferred)',
            source='H2 SDK Development Guide camera table, via search; Robotixmarket listing')
WIDTH, HEIGHT = SPEC['width'], SPEC['height']
HALF = np.radians([SPEC['hfov_deg'], SPEC['vfov_deg']])/2
F = float(((WIDTH/2)*HALF[0]+(HEIGHT/2)*HALF[1])/(HALF @ HALF))
CENTER = np.array([(WIDTH-1)/2, (HEIGHT-1)/2])
ROI = (500, 586, 880, 720)  # x0, y0, width, height in sensor pixels; even = RGGB phase
BIN = 5
SHAPE = (ROI[3]//BIN, ROI[2]//BIN)  # 144 x 176, the DINOv2 input
FRAME_MS = 1000/SPEC['fps']
FULL_WELL, WHITE, READ = 6000., 4800., 2.5  # electrons; ADC 4095 at full well
GAIN = (1.2, 2.8)  # analog gain, mapped from the scene noise draw .6..1.4
RENDER = 1.03*F  # pinhole focal (px); worst-case sampling at F alone is 0.987
_LUT = np.where(np.arange(256)/255 <= .04045, np.arange(256)/255/12.92,
                ((np.arange(256)/255+.055)/1.055)**2.4).astype('f')


def rays(uv: np.ndarray) -> np.ndarray:
    """Sensor pixel centres -> unit rays (right, down, forward)."""
    d = np.asarray(uv, float)-CENTER
    r = np.hypot(d[..., 0], d[..., 1])
    theta = r/F
    scale = np.where(r > 0, np.sin(theta)/np.where(r > 0, r, 1.), 0.)
    return np.concatenate((d*scale[..., None], np.cos(theta)[..., None]), axis=-1)


def pixels(d: np.ndarray) -> np.ndarray:
    """Rays (right, down, forward) -> sensor pixel coordinates."""
    d = np.asarray(d, float)
    r = np.hypot(d[..., 0], d[..., 1])
    theta = np.arctan2(r, d[..., 2])
    scale = np.where(r > 0, F*theta/np.where(r > 0, r, 1.), F/np.maximum(d[..., 2], 1e-12))
    return CENTER+d[..., :2]*scale[..., None]


def binned(uv: np.ndarray) -> np.ndarray:
    """Sensor pixel coordinates -> coordinates in the 176x144 binned window."""
    return (np.asarray(uv, float)-[ROI[0], ROI[1]]-(BIN-1)/2)/BIN


def gain(noise: float) -> float:
    lo, hi = GAIN
    return lo+(hi-lo)*(noise-.6)/.8


def to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0., 1.)
    return np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)


def expose(window: np.ndarray, analog: float, rng: np.random.Generator) -> np.ndarray:
    """One eye: rendered radiance (8-bit sRGB) -> binned 8-bit sRGB pixels."""
    h, w = ROI[3], ROI[2]
    if window.shape != (h, w, 3) or window.dtype != np.uint8 or not GAIN[0] <= analog <= GAIN[1]:
        raise ValueError('Unexpected sensor window')
    lin = _LUT[window]
    raw = np.empty((h, w), 'f')
    raw[0::2, 0::2] = lin[0::2, 0::2, 0]
    raw[0::2, 1::2] = lin[0::2, 1::2, 1]
    raw[1::2, 0::2] = lin[1::2, 0::2, 1]
    raw[1::2, 1::2] = lin[1::2, 1::2, 2]
    electrons = np.minimum(rng.poisson(raw*(WHITE/analog)).astype('f'), FULL_WELL)
    electrons += rng.standard_normal(raw.shape, dtype=np.float32)*READ
    dn = np.clip(np.rint(electrons*analog*4095/FULL_WELL), 0, 4095).astype(np.uint16)
    rgb = cv2.cvtColor(dn, cv2.COLOR_BayerRGGB2RGB).astype('f')*(FULL_WELL/(4095*WHITE))
    small = rgb.reshape(SHAPE[0], BIN, SHAPE[1], BIN, 3).mean((1, 3))
    return np.rint(to_srgb(small)*255).astype(np.uint8)


class Optics:
    """Remap from a rotated pinhole render to the sensor read-out window."""
    def __init__(self) -> None:
        x0, y0, w, h = ROI
        u, v = np.meshgrid(np.arange(x0, x0+w, dtype=float), np.arange(y0, y0+h, dtype=float))
        d = rays(np.stack((u, v), -1))
        axis = rays(np.array([x0+(w-1)/2, y0+(h-1)/2]))
        right = np.cross([0., 1., 0.], axis)
        right /= np.linalg.norm(right)
        self.R = np.column_stack((right, np.cross(axis, right), axis))
        local = d @ self.R
        tx, ty = [abs(local[..., i]/local[..., 2]).max() for i in (0, 1)]
        self.height, self.width = int(2*np.ceil(RENDER*ty))+4, int(2*np.ceil(RENDER*tx))+4
        self.fovy = float(np.degrees(2*np.arctan(self.height/(2*RENDER))))
        self.mapx = (RENDER*local[..., 0]/local[..., 2]+(self.width-1)/2).astype('f')
        self.mapy = (RENDER*local[..., 1]/local[..., 2]+(self.height-1)/2).astype('f')
        flip = np.diag([1., -1., -1.])  # optical (right, down, forward) <-> MuJoCo camera
        self.local = flip @ self.R @ flip


class Eyes:
    """Scratch MjData, never a forward pass on the live solver."""
    def __init__(self, model: mj.MjModel) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.optics = Optics()
        self.ids = [model.camera(name).id for name in EYES]
        if model.cam_sensorsize[self.ids].any():
            raise ValueError('Expected fovy head cameras')
        quats = []
        for i in self.ids:
            body = np.empty(9)
            mj.mju_quat2Mat(body, model.cam_quat[i])
            q = np.empty(4)
            mj.mju_mat2Quat(q, (body.reshape(3, 3) @ self.optics.local).ravel())
            quats.append(q)
        self.quats = np.array(quats)
        vis = model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, self.optics.width), max(vis.offheight, self.optics.height)
        from coforobo.rendering import render_backend
        self.warp = None
        self.view = None
        if render_backend()=='warp':
            from types import SimpleNamespace

            from coforobo.perception.warp_stereo import WarpStereo
            g = SimpleNamespace(rh=self.optics.height,rw=self.optics.width,fovy=self.optics.fovy)
            self.warp = WarpStereo(model,self.ids,self.quats,g)
        else:
            self.view = SurfaceView(mj.Renderer(model, height=self.optics.height, width=self.optics.width))

    def windows(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int,
                lamp: np.ndarray | None = None) -> np.ndarray:
        """Noise-free radiance in both read-out windows, left first."""
        m, o = self.model, self.optics
        if self.warp is not None:
            raw = self.warp.capture(qpos,height,dose,tick,None,lamp=lamp).cpu().numpy()
            self.data.qpos[:] = qpos
            mj.mj_kinematics(m,self.data)
            mj.mj_camlight(m,self.data)
            return np.stack([cv2.remap(image,o.mapx,o.mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                             for image in raw])
        assert self.view is not None
        self.view.set(m, height, dose, tick)
        if lamp is not None:  # offline indicator counterfactuals only
            m.geom('run_lamp').rgba[:] = lamp
        saved = m.cam_quat[self.ids].copy(), m.cam_fovy[self.ids].copy()
        try:
            m.cam_quat[self.ids], m.cam_fovy[self.ids] = self.quats, o.fovy
            self.data.qpos[:] = qpos
            mj.mj_forward(m, self.data)
            images = []
            for name in EYES:
                self.view.update_scene(self.data, camera=name)
                images.append(cv2.remap(self.view.render(), o.mapx, o.mapy, cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT))
        finally:
            m.cam_quat[self.ids], m.cam_fovy[self.ids] = saved
        return np.stack(images)

    def frame(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int, noise: float,
              rng: np.random.Generator, lamp: np.ndarray | None = None) -> np.ndarray:
        analog = gain(noise)
        return np.stack([expose(w, analog, rng) for w in self.windows(qpos, height, dose, tick, lamp)])

    def close(self) -> None:
        if self.view is not None:
            self.view.close()
        if self.warp is not None:
            self.warp.close()


def full_frame(model: mj.MjModel, data: mj.MjData, eye: str, scale: float = .5,
               height: np.ndarray | None = None, dose: float = 0., tick: int = 0) -> np.ndarray:
    """Whole-sensor preview (documentation only) from five cube faces."""
    over = 1.04  # faces overlap; no unsampled seams
    size = int(np.ceil(2*F*scale*over))+2
    focal = size/(2*over)
    w, h = int(WIDTH*scale), int(HEIGHT*scale)
    u, v = np.meshgrid((np.arange(w)+.5)/scale-.5, (np.arange(h)+.5)/scale-.5)
    d = rays(np.stack((u, v), -1))
    out = np.zeros((h, w, 3), np.uint8)
    faces = {'f': np.eye(3), 'r': np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),
             'l': np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
             'd': np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), 'u': np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])}
    i = model.camera(eye).id
    saved = model.cam_quat[i].copy(), model.cam_fovy[i].copy()
    vis = model.vis.global_
    vis.offwidth, vis.offheight = max(vis.offwidth, size), max(vis.offheight, size)
    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    flip = np.diag([1., -1., -1.])
    body = np.empty(9)
    mj.mju_quat2Mat(body, saved[0])
    with mj.Renderer(model, height=size, width=size) as renderer:
        view = SurfaceView(renderer)
        if height is not None:
            view.set(model, height, dose, tick)
        try:
            for R in faces.values():
                R = np.asarray(R, float).T  # columns: face axes in optical coordinates
                q = np.empty(4)
                mj.mju_mat2Quat(q, (body.reshape(3, 3) @ flip @ R @ flip).ravel())
                model.cam_quat[i], model.cam_fovy[i] = q, float(np.degrees(2*np.arctan(over)))
                mj.mj_forward(model, scratch)
                view.update_scene(scratch, camera=eye)
                image = view.render()
                local = d @ R
                mask = (local[..., 2] > 0) & (abs(local[..., 0]) <= local[..., 2]) & (abs(local[..., 1]) <= local[..., 2])
                fx = focal*local[..., 0]/np.where(mask, local[..., 2], 1)+(size-1)/2
                fy = focal*local[..., 1]/np.where(mask, local[..., 2], 1)+(size-1)/2
                sample = cv2.remap(image, fx.astype('f'), fy.astype('f'), cv2.INTER_LINEAR)
                out[mask] = sample[mask]
        finally:
            model.cam_quat[i], model.cam_fovy[i] = saved
    return out
