"""Teacher-only inspection camera. Pixel coordinates are (u right, v down), in mm world units."""
from typing import Literal

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.head_camera import FOCAL, PRINCIPAL

View = Literal['collage', 'top', 'oblique', 'side', 'stereo', 'depth']
# MuJoCo orbit azimuth, elevation, range (mm). Top: +X right, +Y up.
PRESETS = {'top': (90, -90, 460), 'oblique': (300, -56, 610), 'side': (310, -12, 465)}
HEIGHT, WIDTH = 640, 896
TILE_H, TILE_W = 400, 560
# Fixed station-relative cameras. Do not follow the hand or the object: motion should
# remain measurable between calls. Last field: orthographic field height in mm.
# The last camera sits between the grinder and basket, looking along the handle.
PANELS = {
    'top':      (90, -90, 500, (0, 0, 100), 350),
    'overview': (155, -48, 619, (4, -33, 65), None),
    'side':     (315, 0, 500, (-60, 0, 111), 275),
    'end':      (225, -10, 246, (-40, -40, 77), 320),
}


def object_pose(model, data):
    """One fixed object frame, not the robot hand or a proposed grasp."""
    basket = data.body('basket')
    # The MJCF handle is diagonal in body coordinates. Choose a meaningful local +X.
    try:
        x, y = -model.geom('heel').pos[:2]
    except KeyError:
        # Heel-free portafilter: local +X points from handle end to basket.
        from coforobo.scene.tools import portafilter as pf
        x, y = -pf.ALONG[:2]
    local = Rotation.from_euler('z', np.arctan2(y, x)).as_matrix()
    rotation = basket.xmat.reshape(3, 3) @ local
    angles = Rotation.from_matrix(rotation).as_euler('ZYX', degrees=True)
    return dict(position_mm=(basket.xpos*1000).round(3).tolist(),
                yaw_pitch_roll_deg=angles.round(3).tolist(), R_station_from_object=rotation.round(7).tolist())


def projection(origin_mm, rotation, focal, center):
    k = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]])
    return k @ rotation.T @ np.column_stack((np.eye(3), -origin_mm))


def pixel(P, xyz):
    u, v, depth = P @ np.r_[xyz, 1.]
    if depth <= 0:
        return None
    return tuple(np.rint([u/depth, v/depth]).astype(int))


def label(image, at, text, color, size=.52):
    font = cv2.FONT_HERSHEY_DUPLEX
    (width, height), _ = cv2.getTextSize(text, font, size, 1)
    x, y = at
    if x < 2 or x+width+2 >= image.shape[1] or y < height+3 or y+5 >= image.shape[0]:
        return
    cv2.rectangle(image, (x-3, y-height-3), (x+width+3, y+5), (18, 30, 43), -1)
    cv2.putText(image, text, at, font, size, color, 1, cv2.LINE_AA)


def rulers(image, P, surface, half_size, elevation, *, panel=None):
    """Metric station axes on the mat perimeter. Labels are absolute, not local offsets."""
    x, y, z = surface
    dx, dy = half_size
    # The +X/+Y corner keeps both rulers on the near edges in panels B and D.
    corner = np.array([x+dx, y+dy if panel else y-dy, z])
    pivot = pixel(P, corner)
    if pivot is None:
        return
    top = elevation <= -85
    signs = {'overview': (1, -1, -1), 'end': (1, -1, 1), None: (-1, 1, -1)}[panel]
    extensions = (26, 26, 0) if panel else (25, 21, 0)
    for axis, lo, hi, color in [(0, x-dx, x+dx, (255, 129, 115)), (1, y-dy, y+dy, (85, 246, 165)),
                                 (2, z, z+160, (112, 195, 255))]:
        if axis == 2 and top:
            continue
        unit = np.eye(3)[axis]
        base = corner-corner[axis]*unit
        tip = hi + extensions[axis]
        start, end = [pixel(P, base+t*unit) for t in (lo, tip)]
        if start is None or end is None:
            continue
        delta = np.subtract(end, start)
        length = np.linalg.norm(delta)
        if length < 45:
            continue
        along = delta/length
        normal = np.array([along[1], -along[0]])*signs[axis]
        # In D the two horizontal arrows nearly overlap at the corner.
        clearance = 63 if panel == 'end' and axis != 2 else (25 if panel else 32)
        spacing = (31 if axis == 1 else 22) if panel else 43
        for ink, width in [((16, 23, 38), 4), (color, 2)]:
            cv2.arrowedLine(image, start, end, ink, width, cv2.LINE_AA, tipLength=12/length)
        last = None
        for value in range(int(np.ceil(lo/10))*10, int(hi)+1, 10):
            point = pixel(P, base+value*unit)
            if point is None or np.linalg.norm(np.subtract(point, end)) < 12:
                continue
            major = value % 50 == 0
            tick = np.rint(point+normal*(8 if major else 4)).astype(int)
            cv2.line(image, point, tuple(tick), color, 2 if major else 1, cv2.LINE_AA)
            if panel == 'overview' and axis == 0 and np.linalg.norm(np.subtract(point, start)) < 22:
                continue  # Keep the far edge of the basket visible during lift.
            if major and np.linalg.norm(np.subtract(point, pivot)) > clearance and (
                    last is None or np.linalg.norm(np.subtract(point, last)) > spacing):
                gap = 21 if panel and axis != 2 else 28
                at = np.rint(point+normal*gap+[-12, 5]).astype(int)
                label(image, tuple(at), str(value), color, .44 if panel else .52)
                last = point
        offset = [-3, 27] if panel == 'overview' and axis == 1 else [-10, 5]
        at = np.rint(end+along*18+offset).astype(int)
        label(image, tuple(at), '+'+'XYZ'[axis], color, .53 if panel else .65)
    if panel:
        return
    cv2.rectangle(image, (0, 0), (412 if top else 310, 38), (18, 30, 43), -1)
    label(image, (14, 26), f'10 mm / tick    |    mat Z = {z:.0f} mm', (245, 249, 255), .55)
    if top:
        label(image, (320, 26), '+Z out', (112, 195, 255), .55)


def tile(image, index):
    row, col = divmod(index, 2)
    return image[row*TILE_H:(row+1)*TILE_H, col*TILE_W:(col+1)*TILE_W]


def panel_guides(image, name, P, surface, half_size):
    """Keep the centre clear for the hand and portafilter."""
    ink = (234, 244, 252)
    x, y, z = surface
    if name == 'top':
        dx, dy = half_size
        for i, lo, hi, color in [(0, x-dx, x+dx, (255, 139, 120)), (1, y-dy, y+dy, (94, 243, 181))]:
            def at(value):
                point = [value, y-dy, z] if i == 0 else [x+dx, value, z]
                return np.array(pixel(P, point))

            normal = np.array([0, 1] if i == 0 else [1, 0])
            for shade, thickness in [((18, 30, 43), 4), (color, 2)]:
                cv2.arrowedLine(image, tuple(at(lo)), tuple(at(hi+14)), shade, thickness, cv2.LINE_AA, tipLength=.03)
            for v in range(int(np.ceil(lo/10))*10, int(hi)+1, 10):
                pt = at(v)
                end = tuple(pt+normal*(8 if v%50 == 0 else 5))
                cv2.line(image, tuple(pt), end, (18, 30, 43), 2, cv2.LINE_AA)
                cv2.line(image, tuple(pt), end, color, 1, cv2.LINE_AA)
                if v%50 == 0:
                    label(image, tuple(pt+([-13, 24] if i == 0 else [13, 5])), str(v), color, .44)
            label(image, tuple(at(hi+14)+([6, 6] if i == 0 else [-10, -5])), '+'+'XY'[i], color, .54)
    elif name == 'side':
        color = (110, 211, 255)
        bottom = pixel(P, surface)[1]
        cv2.arrowedLine(image, (51, bottom), (51, 40), color, 2, cv2.LINE_AA, tipLength=.04)
        for v in range(int(np.ceil(z/10))*10, int(z)+240, 10):
            row = pixel(P, [x, y, v])[1]
            if row < 48:
                break
            cv2.line(image, (51, row), (60 if v%50 == 0 else 56, row), color, 1)
            if v%50 == 0:
                label(image, (6, row+5), str(v), color, .46)
        label(image, (6, bottom+22), f'mat {z:.0f} mm', ink, .46)
    elif name in ('overview', 'end'):
        rulers(image, P, surface, half_size, PANELS[name][1], panel=name)
    title = {'top': 'A   TOP   /   XY mm', 'overview': 'B   OVERVIEW',
             'side': 'C   SIDE   /   +Z mm', 'end': 'D   END   /   FINGERS'}[name]
    label(image, (12, 24), title, ink, .56)
    cv2.rectangle(image, (0, 0), (TILE_W-1, TILE_H-1), (18, 30, 43), 2)


def orbit(azimuth, elevation, distance, aim):
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance*.001
    cam.lookat[:] = aim*.001
    return cam


class InspectionCamera:
    def __init__(self, model, data):
        self.renderer = mj.Renderer(model, height=HEIGHT, width=WIDTH)
        self.surface = data.geom('mat').xpos.copy()*1000
        self.surface[2] += model.geom('mat').size[2]*1000
        self.half_size = model.geom('mat').size[:2]*1000
        self.panels = [(orbit(a, b, d, self.surface+offset), span) for a, b, d, offset, span in PANELS.values()]
        self._collage_tick = None
        self.configure('collage')

    def configure(self, view, azimuth_deg=None, elevation_deg=None, distance_mm=None, lookat_mm=None, axes=True):
        if view in ('collage', 'stereo', 'depth'):
            if any(v is not None for v in (azimuth_deg, elevation_deg, distance_mm, lookat_mm)):
                raise ValueError('Fixed view. Use top, oblique or side to orbit.')
            self.settings = dict(view=view, axes=axes if view == 'collage' else False)
            return
        a, b, d = PRESETS[view]
        az = a if azimuth_deg is None else azimuth_deg
        el = b if elevation_deg is None else elevation_deg
        distance = d if distance_mm is None else distance_mm
        aim = self.surface+[-20, 0, 60] if lookat_mm is None else np.asarray(lookat_mm, dtype=float)
        if not (-360 <= az <= 360 and -90 <= el <= 0 and 160 <= distance <= 1600):
            raise ValueError('Use azimuth -360..360, elevation -90..0 deg and distance 160..1600 mm')
        if aim.shape != (3,) or not np.isfinite(aim).all() or np.linalg.norm(aim-self.surface) > 600:
            raise ValueError('lookat_mm: [x,y,z] within 600 mm of the mat centre')
        self.cam = orbit(az, el, distance, aim)
        self.settings = dict(view=view, axes=axes, azimuth_deg=az, elevation_deg=el,
                             distance_mm=distance, lookat_mm=aim.round(3).tolist())

    def _render_view(self, data, camera, span=None, *, tile=False):
        self.renderer.update_scene(data, camera=camera)
        cameras = self.renderer.scene.camera
        if span is not None:
            # Modify only this render's GL scene, never the simulation model/head cameras.
            for eye in cameras:
                eye.orthographic = 1
                eye.frustum_top, eye.frustum_bottom = span/2000, -span/2000
        rgb = self.renderer.render()
        if tile:
            rgb = cv2.resize(rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
        gl = mj.mjv_averageCamera(*cameras)
        rot = np.column_stack((np.cross(gl.forward, gl.up), -gl.up, gl.forward))
        centre = np.array([(w-1)/2, (h-1)/2])
        if span is None:
            focal = h*gl.frustum_near/(gl.frustum_top-gl.frustum_bottom)
            P = projection(gl.pos*1000, rot, focal, centre)
        else:
            axes = rot[:, :2].T*(h/span)
            P = np.zeros((3, 4))
            P[:2, :3] = axes
            P[:2, 3] = centre - axes @ (gl.pos*1000)
            P[2, 3] = 1
        return rgb, P

    def _collage(self, data, tick):
        # A paused world may get many preview/compute calls. Reuse exactly the same raw pixels.
        if tick is not None and tick == self._collage_tick:
            return self._cached_collage
        raw = np.empty((2*TILE_H, 2*TILE_W, 3), dtype=np.uint8)
        matrices = []
        for i, (cam, span) in enumerate(self.panels):
            rgb, P = self._render_view(data, cam, span, tile=True)
            tile(raw, i)[:] = rgb
            matrices.append(P)
        self._cached_collage = raw, matrices
        self._collage_tick = tick
        return self._cached_collage

    def render(self, data, pair, preview_mm=None, *, tick=None, depth=None, valid=None):
        view = self.settings['view']
        meta = dict(**self.settings, mat_center_top_mm=self.surface.round(3).tolist())
        if view == 'collage':
            raw, matrices = self._collage(data, tick)
            meta.update(panels=list(PANELS), tile_wh=[TILE_W, TILE_H])
        elif view == 'stereo':
            raw = np.hstack(pair.rgb)
            matrices = [projection(o*1000, rot, FOCAL, PRINCIPAL) for o, rot in zip(pair.origins, pair.rotations)]
        elif view == 'depth':
            if depth is None or valid is None:
                raise ValueError('Depth map unavailable for this frame')
            from .depth import visualize
            raw = visualize(depth, valid)
            matrices = []
            meta['depth_units'] = 'm'
            meta['depth_colormap'] = 'turbo; black invalid'
        else:
            raw, P = self._render_view(data, self.cam)
            matrices = [P]
        visible = raw.copy()
        marked = False
        for i, P in enumerate(matrices):
            # As for stereo, P is local to the individual image, not the entire mosaic.
            if view == 'collage':
                panel = tile(visible, i)
                if self.settings['axes']:
                    panel_guides(panel, meta['panels'][i], P, self.surface, self.half_size)
            else:
                width = raw.shape[1]//len(matrices)
                panel = visible[:, i*width:(i+1)*width]
                if self.settings['axes']:
                    rulers(panel, P, self.surface, self.half_size, self.settings['elevation_deg'])
            if preview_mm is not None:
                at = pixel(P, preview_mm)
                if at is not None and 0 <= at[0] < panel.shape[1] and 0 <= at[1] < panel.shape[0]:
                    cv2.drawMarker(panel, at, (255, 196, 33), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
                    label(panel, (at[0]+12, at[1]-10), 'TCP', (255, 196, 33))
                    marked = True
        if preview_mm is not None and not marked:
            raise ValueError('Proposed TCP outside view. Change camera or zoom out.')
        meta['P_mm'] = [p.round(7).tolist() for p in matrices]
        return raw, visible, meta
