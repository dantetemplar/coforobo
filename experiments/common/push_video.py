"""External replay annotation only. Never draw force markers in an H2 camera."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.night.audit_stream import setup
from coforobo.render.stream_video import FPS, encode
from coforobo.render.video_layout import shot
from experiments.common.appearance import before, grounds
from experiments.common.disturb import LINKS, recorded_push

TRACE_MS = 2000


@dataclass(frozen=True)
class Marker:
    target: str
    start: int
    duration: int
    fx: float
    fy: float

    @property
    def link(self):
        return 'basket' if self.target == 'tool' else LINKS[self.target]

    @property
    def color(self):
        return (.02, .78, 1.) if self.target == 'tool' else (1., .28, .035)

    def age(self, ms):
        """Negative while active, nonnegative for a fading historical annotation."""
        age = ms-self.start-self.duration
        return age if self.start <= ms and age < TRACE_MS else None


def markers(log):
    pulse, trace = recorded_push(log)
    out = []
    stop = len(log['dose'])*round(float(log['dt'])*1000)
    if pulse is not None:
        expected = np.zeros((stop, 6))
        expected[pulse.start:pulse.start+pulse.duration, :2] = pulse.fx, pulse.fy
        np.testing.assert_array_equal(trace, expected)
        out.append(Marker(pulse.target, pulse.start, pulse.duration, pulse.fx, pulse.fy))
    if 'air_impulse' in log:
        t, duration, fx, fy = log['air_impulse']
        out.append(Marker('tool', int(t), int(duration), fx, fy))
    elif 'disturbance' in log and len(log['disturbance']):
        t, fx, fy = log['disturbance']
        out.append(Marker('tool', int(t), 20 if 'qpos_before' in log else 25, fx, fy))
    return [Marker(p.target, p.start, min(p.duration, stop-p.start), p.fx, p.fy)
            for p in out if p.start < stop]


def arrow_points(data, event):
    """Point toward the COM along the actual world force, stopping at the visible shell."""
    model = data.model
    body = model.body(event.link)
    center = data.xipos[body.id]
    axis = np.array([event.fx, event.fy, 0.])/np.hypot(event.fx, event.fy)
    origin = center-.5*axis
    distance = .5
    first = body.geomadr.item()
    for i in range(first, first+body.geomnum.item()):
        kind = model.geom_type[i]
        if model.geom_group[i] > 2 or model.geom_rgba[i, 3] == 0:
            continue
        if kind == mj.mjtGeom.mjGEOM_MESH:
            hit = mj.mj_rayMesh(model, data, i, origin, axis)
        else:
            hit = mj.mju_rayGeom(data.geom_xpos[i], data.geom_xmat[i], model.geom_size[i], origin, axis, kind)
        if 0 <= hit < distance:
            distance = hit
    tip = origin+(distance-.003)*axis
    return tip-.215*axis, tip


def add_arrows(scene, data, events, ms):
    """Decorate the current external GL scene only. No geoms in the physical model."""
    for event in events:
        age = event.age(ms)
        if age is None:
            continue
        if scene.ngeom >= scene.maxgeom:
            raise ValueError('No space for a 3D arrow in the replay scene')
        t = max(0, age)/TRACE_MS
        opacity = 1-t*t*(3-2*t)
        geom = scene.geoms[scene.ngeom]
        kind = mj.mjtGeom.mjGEOM_ARROW
        mj.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array([*event.color, opacity], dtype=np.float32))
        mj.mjv_connector(geom, kind, .017, *arrow_points(data, event))
        # MuJoCo's single-ended arrow draws only half of size[2].
        geom.size[2] *= 2
        geom.category = mj.mjtCatBit.mjCAT_DECOR
        geom.emission = .15
        geom.specular = .65
        geom.shininess = .4
        geom.castshadow = 0
        scene.ngeom += 1


class Overview:
    """Insert 3D arrows into the first shot only. Subsequent camera updates rebuild the scene."""
    def __init__(self, renderer, events, ms):
        self.renderer = renderer
        self.events = events
        self.ms = ms
        self.height = renderer.height
        self.first = True

    def update_scene(self, data, *, camera):
        if self.first and self.events:
            # Keep the incoming side visible, including the far arm and lateral torso push.
            pulse = self.events[0]
            if pulse.target == 'right_arm':
                camera.azimuth = 106
                camera.lookat[:2] = [.175, 0.]
            elif pulse.target == 'torso' and pulse.fy > 0:
                camera.azimuth, camera.elevation = 168, -37
                camera.lookat[:2] = [.175, 0.]
            elif pulse.target == 'left_arm':
                camera.azimuth = 267
        self.renderer.update_scene(data, camera=camera)
        if self.first:
            add_arrows(self.renderer.scene, data, self.events, self.ms)
            self.first = False

    def render(self):
        return self.renderer.render()


def segment(folder, index, output):
    with np.load(folder/'world.npz') as src:
        log = {k: src[k] for k in ('truth', 'grinder_xy', 'dose', 'dt', 'qpos', 'torso_push', 'torso_force',
                                    'robot_push', 'robot_target', 'robot_force', 'air_impulse') if k in src}
        if 'station_xy' in src or 'qpos_before' in src or float(log['dt']) != .001:
            raise ValueError('Expected a stationary fixture and native 1 ms record')
    events = markers(log)
    if not events:
        raise ValueError(f'No recorded impulse in {folder}')
    start = min(p.start for p in events)
    model = setup(log)
    model.vis.global_.offwidth = max(1280, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(720, model.vis.global_.offheight)
    data = mj.MjData(model)
    azimuth = 243 if events[0].target == 'head' else 302
    begin, end = max(0, start-1400), min(start+2600, len(log['qpos']))
    with mj.Renderer(model, height=720, width=1280) as renderer:
        for ms in range(begin, end, 1000//FPS):
            data.qpos[:] = log['qpos'][ms]
            grounds(model, before(log['dose'], ms))
            mj.mj_forward(model, data)
            overview = Overview(renderer, events, ms)
            view = Image.fromarray(shot(overview, data, azimuth, -19, 1.14, [.175, 0, 1.115]))
            if ms == start:
                with output.with_name(f'{output.stem}_{index:02d}.png').open('xb') as f:
                    view.save(f, format='PNG')
            yield view


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    encode(args.output, (frame for i, folder in enumerate(args.folders, 1)
                         for frame in segment(folder, i, args.output)))
