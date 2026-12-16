"""Merged stereo RGB-D frame for the H2 head (version h2-rgbd-1).

Both fisheye eyes (lens and sensor model of fisheye.py, h2-fisheye-1) are
read out over a window covering the work area, developed at full sensor
resolution (shot/read noise, 12-bit ADC, RGGB demosaic), then rectified
into one common pinhole frame. The eyes are parallel and the 60 mm
baseline lies along the optical x axis, so the rectifying rotation is a
pure pitch and epipolar lines are image rows. Depth comes only from
matching the two rectified images (SGBM here; learned matchers in
stereo_bench). The renderer depth buffer is produced only by
`Truth`, for evaluation and training labels, never for the actor.
"""
from __future__ import annotations

import os

import cv2
import mujoco as mj
import numpy as np
from coforobo_h2.stereo import EYES

from coforobo.perception import fisheye as fe
from coforobo.rendering import SurfaceView

VERSION = 'h2-rgbd-1'
BASELINE = .060
# Work area in the eye optical frame: tan(x/z) and tan(y/z) bounds before the
# pitch, about the old 176x144 window plus margin for the tamper and hands.
SPAN_X = (-.92, .52)
SPAN_Y = (-.30, .92)
SCALE = 2  # rectified output at half sensor density
FOCAL = fe.F/SCALE
MAX_DISPARITY = 128  # 380.5 px * 60 mm / 128 = 0.18 m nearest depth


def pitch(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


class Geometry:
    """Rectified grid, fisheye read-out window and remap tables (both eyes)."""
    def __init__(self) -> None:
        y0, y1 = np.arctan(SPAN_Y)
        self.R = pitch(-(y0+y1)/2)  # columns: rectified axes in eye optical frame
        half = np.tan((y1-y0)/2)
        rotated = []
        for tx in SPAN_X:  # horizontal extent after the pitch (pinhole keeps rows)
            for ty in SPAN_Y:
                d = self.R.T @ np.array([tx, ty, 1.])
                rotated.append(d[0]/d[2])
        x0, x1 = min(rotated), max(rotated)
        self.width = int(np.ceil(FOCAL*(x1-x0)/32))*32
        self.height = int(np.ceil(FOCAL*2*half/32))*32
        self.cx = -x0*FOCAL+(self.width-FOCAL*(x1-x0))/2-.5
        self.cy = (self.height-1)/2
        # Matching grid: MAX_DISPARITY extra columns on the left, so that every
        # output pixel can find its partner in the other eye (both fisheyes see
        # far wider than the output). Output = matching grid[:, MARGIN:].
        self.margin = MAX_DISPARITY
        self.match = self.width+self.margin
        # Full-density grid (SCALE x SCALE per output pixel), area-averaged later.
        u = (np.arange(self.match*SCALE)+.5)/SCALE-.5-self.margin
        v = (np.arange(self.height*SCALE)+.5)/SCALE-.5
        uu, vv = np.meshgrid(u, v)
        d = np.stack(((uu-self.cx)/FOCAL, (vv-self.cy)/FOCAL, np.ones_like(uu)), -1) @ self.R.T
        sensor = fe.pixels(d)
        lo = np.floor(sensor.reshape(-1, 2).min(0))-4
        hi = np.ceil(sensor.reshape(-1, 2).max(0))+4
        lo -= lo % 2
        self.roi = (int(lo[0]), int(lo[1]), int(hi[0]-lo[0]+1)//2*2+2, int(hi[1]-lo[1]+1)//2*2+2)
        rx, ry, rw, rh = self.roi
        if rx < 0 or ry < 0 or rx+rw > fe.WIDTH or ry+rh > fe.HEIGHT:
            raise ValueError('Rectified view exceeds the sensor')
        self.mapx = (sensor[..., 0]-rx).astype('f')
        self.mapy = (sensor[..., 1]-ry).astype('f')
        # Pinhole render (rotated to the read-out centre) feeding the fisheye window.
        uu, vv = np.meshgrid(np.arange(rx, rx+rw, dtype=float), np.arange(ry, ry+rh, dtype=float))
        rays = fe.rays(np.stack((uu, vv), -1))
        axis = fe.rays(np.array([rx+(rw-1)/2, ry+(rh-1)/2]))
        right = np.cross([0., 1., 0.], axis)
        right /= np.linalg.norm(right)
        self.Rr = np.column_stack((right, np.cross(axis, right), axis))
        local = rays @ self.Rr
        tx, ty = [abs(local[..., i]/local[..., 2]).max() for i in (0, 1)]
        self.rh, self.rw = int(2*np.ceil(fe.RENDER*ty))+4, int(2*np.ceil(fe.RENDER*tx))+4
        self.fovy = float(np.degrees(2*np.arctan(self.rh/(2*fe.RENDER))))
        self.renderx = (fe.RENDER*local[..., 0]/local[..., 2]+(self.rw-1)/2).astype('f')
        self.rendery = (fe.RENDER*local[..., 1]/local[..., 2]+(self.rh-1)/2).astype('f')
        flip = np.diag([1., -1., -1.])
        self.local = flip @ self.Rr @ flip
        # Evaluation only: rectified output pixel -> render pixel and z scale.
        u, v = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        d = np.stack(((u-self.cx)/FOCAL, (v-self.cy)/FOCAL, np.ones_like(u)), -1)
        inrender = d @ (self.R.T @ self.Rr)  # rectified -> render coordinates (row vectors)
        self.truthx = np.rint(fe.RENDER*inrender[..., 0]/inrender[..., 2]+(self.rw-1)/2).astype(int)
        self.truthy = np.rint(fe.RENDER*inrender[..., 1]/inrender[..., 2]+(self.rh-1)/2).astype(int)
        self.zscale = 1./inrender[..., 2]  # render z -> rectified z for the same ray (z_rect = 1)

    def describe(self) -> dict[str, object]:
        return dict(version=VERSION, width=self.width, height=self.height, margin=self.margin, focal_px=FOCAL,
                    cx=self.cx, cy=self.cy,
                    pitch_deg=float(np.degrees(np.arctan2(self.R[2, 1], self.R[1, 1]))), baseline_m=BASELINE,
                    readout=self.roi, render=[self.rw, self.rh], max_disparity=MAX_DISPARITY,
                    nearest_m=FOCAL*BASELINE/MAX_DISPARITY)


def develop(window: np.ndarray, analog: float, rng: np.random.Generator) -> np.ndarray:
    """Fisheye sensor pipeline at full resolution -> linear RGB (white = 1)."""
    h, w = window.shape[:2]
    if window.dtype != np.uint8 or h % 2 or w % 2 or not fe.GAIN[0] <= analog <= fe.GAIN[1]:
        raise ValueError('Unexpected sensor window')
    raw = np.empty((h, w), 'f')
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        raw[i::2, j::2] = fe._LUT[window[i::2, j::2, i+j]]
    electrons = np.minimum(rng.poisson(raw*(fe.WHITE/analog)).astype('f'), fe.FULL_WELL)
    electrons += rng.standard_normal(raw.shape, dtype=np.float32)*fe.READ
    dn = np.clip(np.rint(electrons*analog*4095/fe.FULL_WELL), 0, 4095).astype(np.uint16)
    return cv2.cvtColor(dn, cv2.COLOR_BayerRGGB2RGB).astype('f')*(fe.FULL_WELL/(4095*fe.WHITE))


def rectify(geometry: Geometry, linear: np.ndarray) -> np.ndarray:
    """Full-resolution fisheye window (linear) -> rectified 8-bit sRGB."""
    dense = cv2.remap(linear, geometry.mapx, geometry.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    small = cv2.resize(dense, (geometry.match, geometry.height), interpolation=cv2.INTER_AREA)
    return np.rint(fe.to_srgb(small)*255).astype(np.uint8)


def sensor_backend() -> str:
    from coforobo.physics import policy_device
    return os.environ.get('COFOROBO_SENSOR',policy_device().split(':')[0])


class Eyes:
    """Renders both eyes; returns rectified left/right 8-bit sRGB images."""
    def __init__(self, model: mj.MjModel, geometry: Geometry | None = None, *, renderer: str | None = None) -> None:
        self.model = model
        self.g = geometry or Geometry()
        self.data = mj.MjData(model)
        self.ids = [model.camera(name).id for name in EYES]
        if model.cam_sensorsize[self.ids].any():
            raise ValueError('Expected fovy head cameras')
        quats = []
        for i in self.ids:
            body = np.empty(9)
            mj.mju_quat2Mat(body, model.cam_quat[i])
            q = np.empty(4)
            mj.mju_mat2Quat(q, (body.reshape(3, 3) @ self.g.local).ravel())
            quats.append(q)
        self.quats = np.array(quats)
        vis = model.vis.global_
        vis.offwidth, vis.offheight = max(vis.offwidth, self.g.rw), max(vis.offheight, self.g.rh)
        from coforobo.physics import policy_device
        from coforobo.rendering import render_backend
        device = policy_device()
        renderer = render_backend() if renderer is None else renderer
        sensor = sensor_backend()
        if renderer not in ('warp','egl') or sensor not in ('cpu','cuda'):
            raise ValueError('Expected COFOROBO_RENDER=warp|egl and COFOROBO_SENSOR=cuda|cpu')
        self.sensor = None
        if sensor=='cuda':
            from coforobo.perception.stereo_torch import TensorSensor
            self.sensor = TensorSensor(self.g,device if device.startswith('cuda') else 'cuda:0')
        self.warp = None
        self.view = None
        if renderer=='warp':
            from coforobo.perception.warp_stereo import WarpStereo
            self.warp = WarpStereo(model,self.ids,self.quats,self.g)
        else:
            self.view = SurfaceView(mj.Renderer(model, height=self.g.rh, width=self.g.rw))

    def _render(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int,
                kind: str | None = None, particles: np.ndarray | None = None) -> list[np.ndarray]:
        m, g = self.model, self.g
        if self.warp is not None:
            frames = self.warp.capture(qpos,height,dose,tick,particles,kind)
            if kind in ('depth','segmentation'):
                return frames
            return list(frames.cpu().numpy())
        assert self.view is not None
        self.view.set(m, height, dose, tick, particles)
        saved = m.cam_quat[self.ids].copy(), m.cam_fovy[self.ids].copy()
        r = self.view.renderer
        try:
            m.cam_quat[self.ids], m.cam_fovy[self.ids] = self.quats, g.fovy
            self.data.qpos[:] = qpos
            mj.mj_forward(m, self.data)
            out = []
            for name in EYES[:1] if kind else EYES:
                self.view.update_scene(self.data, camera=name)
                if kind == 'depth':
                    r.enable_depth_rendering()
                elif kind == 'segmentation':
                    r.enable_segmentation_rendering()
                try:
                    out.append(self.view.render())
                finally:
                    r.disable_depth_rendering()
                    r.disable_segmentation_rendering()
        finally:
            m.cam_quat[self.ids], m.cam_fovy[self.ids] = saved
        return out

    def pair(self, qpos: np.ndarray, height: np.ndarray, dose: float, tick: int, noise: float,
             rng: np.random.Generator, particles: np.ndarray | None = None) -> np.ndarray:
        """Rectified left and right over the matching grid (width + margin)."""
        g = self.g
        analog = fe.gain(noise)
        if self.warp is not None and self.sensor is not None:
            return self.sensor.pair(self.warp.capture(qpos,height,dose,tick,particles),analog,rng)
        raw = self._render(qpos, height, dose, tick, particles=particles)
        if self.sensor is not None:
            return self.sensor.pair(raw, analog, rng)
        images = []
        for radiance in raw:
            window = cv2.remap(radiance, g.renderx, g.rendery, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            images.append(rectify(g, develop(window, analog, rng)))
        return np.stack(images)

    def simulator_depth_mm(self,qpos,height,dose,tick,particles=None):
        """Export-only rectified Z for the preceding pair, without stereo estimation."""
        from coforobo.perception.ground_truth import depth_mm
        g = self.g
        if self.warp is not None:
            raw = self.warp.last_depth()
        else:
            raw, = self._render(qpos,height,dose,tick,'depth',particles)
        inside = (g.truthx>=0)&(g.truthx<g.rw)&(g.truthy>=0)&(g.truthy<g.rh)
        z = raw[g.truthy.clip(0,g.rh-1),g.truthx.clip(0,g.rw-1)]
        far = self.model.stat.extent*self.model.vis.map.zfar
        return depth_mm(np.where(inside & (z<far*(1.-1.e-6)),z*g.zscale,0.),np.inf)

    def truth(self, qpos: np.ndarray, height: np.ndarray, dose: float,
              tick: int) -> tuple[np.ndarray, np.ndarray]:
        """Evaluation only: rectified-frame z (m) and segmentation (geom id) of the left eye."""
        g = self.g
        if self.warp is not None:
            # Calibration probes inspect the camera and basket transforms after truth().
            self.data.qpos[:] = qpos
            mj.mj_kinematics(self.warp.model,self.data)
            mj.mj_camlight(self.warp.model,self.data)
        depth, = self._render(qpos, height, dose, tick, 'depth')
        seg, = self._render(qpos, height, dose, tick, 'segmentation')
        inside = (g.truthx >= 0) & (g.truthx < g.rw) & (g.truthy >= 0) & (g.truthy < g.rh)
        x, y = g.truthx.clip(0, g.rw-1), g.truthy.clip(0, g.rh-1)
        z = np.where(inside, depth[y, x]*g.zscale, np.nan)
        ids = np.where(inside & (seg[y, x, 1] == int(mj.mjtObj.mjOBJ_GEOM)), seg[y, x, 0], -1)
        return z.astype('f'), ids.astype(np.int32)

    def close(self) -> None:
        if self.warp is not None:
            self.warp.close()
        if self.view is not None:
            self.view.close()


def sgbm(left: np.ndarray, right: np.ndarray, block: int = 5,
         margin: int = MAX_DISPARITY) -> np.ndarray:
    """Classical semi-global matching with a left-right consistency mask.

    Inputs over the matching grid; output disparity over the output grid.
    """
    def matcher() -> cv2.StereoSGBM:
        return cv2.StereoSGBM_create(minDisparity=0, numDisparities=MAX_DISPARITY, blockSize=block,  # ty: ignore[missing-attribute]
                                     P1=8*3*block**2, P2=32*3*block**2, disp12MaxDiff=1,
                                     preFilterCap=63, uniquenessRatio=10, speckleWindowSize=100,
                                     speckleRange=32, mode=cv2.StereoSGBM_MODE_SGBM_3WAY)
    gl, gr = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (left, right)]
    dl = matcher().compute(gl, gr).astype('f')/16
    dr = matcher().compute(gr[:, ::-1].copy(), gl[:, ::-1].copy()).astype('f')[:, ::-1]/16
    h, w = dl.shape
    xs = np.arange(w)[None, :]-np.rint(np.maximum(dl, 0)).astype(int)
    back = np.take_along_axis(dr, xs.clip(0, w-1), axis=1)
    valid = (dl > 0) & (xs >= 0) & (abs(dl-back) <= 1.)
    return np.where(valid, dl, np.nan).astype('f')[:, margin:]


def depth(disparity: np.ndarray) -> np.ndarray:
    return np.where(disparity > 0, FOCAL*BASELINE/np.where(disparity > 0, disparity, 1.), np.nan).astype('f')
