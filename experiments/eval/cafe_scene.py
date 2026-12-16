"""Presentation only: smooth object animation and two illustrative granular spill tests in MuJoCo."""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from coforobo.audit.video import FPS, encode
from coforobo.env.bare import BareStation
from coforobo.env.granules import PACKETS
from coforobo.env.station import DOSE_MS
from coforobo.rendering import FLECKS, SurfaceView
from coforobo.scene.grinder_fork import TOP
from coforobo.scene.tools.portafilter import ALONG

WIDTH, HEIGHT = 1280, 720
STEP = 1000//FPS

def smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


def station():
    model, bed = BareStation.draw(17876001).build()
    robot = model.body_rootid[model.geom_bodyid] == model.body('pelvis').id
    model.geom_matid[robot] = -1
    model.geom_rgba[robot, 3] = 0
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
    model.vis.quality.shadowsize = 4096
    return model, bed


def shot(view, data, azimuth, elevation, distance, look):
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    cam.lookat[:] = look
    view.update_scene(data, camera=cam)


CYCLE_FPS = 50
DURATION = 29
POUR = 6.4
SWIRL_START, SWIRL_END = 15., 17.6
YAW = -.095


def ease(t, start, end):
    """Minimum-jerk ramp: position, velocity and acceleration join the holds."""
    u = min(1., max(0., (t-start)/(end-start)))
    return u**3*(10+u*(6*u-15))


def transfer(rest, dock):
    """One cubic arc: lift vertically, round the corner, then glide onto the fork."""
    # Tabulate distance once. Equal increments of the Bezier parameter alone
    # would slow the basket at the bend and speed it up again near the spout.
    delta = dock-rest[:3]
    controls = rest[:3]+delta*np.array([[0., 0., 0.], [0., 0., 1.], [.4, .4, 1.16], [1., 1., 1.]])
    u = np.linspace(0., 1., 1001)
    v = 1-u
    points = np.column_stack((v**3, 3*v*v*u, 3*v*u*u, u**3)) @ controls
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return distance/distance[-1], points


def travel_fraction(t):
    """Cruise between two short ramps with continuous speed and acceleration."""
    u = np.clip((t-1.65)/3.45, 0., 1.)
    ramp = .22
    edge = min(u, 1-u)
    if edge < ramp:
        x = edge/ramp
        # Integral of smoothstep velocity.
        distance = ramp*x**3*(1-.5*x)
    else:
        distance = edge-.5*ramp
    progress = distance/(1-ramp)
    return progress if u <= .5 else 1-progress


def cycle_pose(data, t, path, dock, park, landing, level):
    """Independent presentation choreography, not a robot action sequence."""
    holder = data.joint('portafilter').qpos
    tool = data.joint('tamper_free').qpos
    if t < 10.8:
        distances, points = path
        progress = travel_fraction(t)
        holder[:3] = [np.interp(progress, distances, axis) for axis in points.T]
    else:
        holder[:2] = dock[:2]+(landing[:2]-dock[:2])*ease(t, 11.45, 13.7)
        holder[2] = dock[2]+.005*ease(t, 10.8, 11.4)+(landing[2]-dock[2]-.005)*ease(t, 18., 19.4)
    holder[3:] = level(ease(t, 1.65, 2.85)).as_quat(scalar_first=True)

    # Two distinct circles with a matching turn of the handle. Fade the orbit
    # in and out so both the position and the speed return to rest.
    if SWIRL_START < t < SWIRL_END:
        u = (t-SWIRL_START)/(SWIRL_END-SWIRL_START)
        angle = 4*np.pi*u
        amplitude = ease(u, 0., .18)*ease(1-u, 0., .18)
        holder[:2] += .014*amplitude*np.array([np.cos(angle), np.sin(angle)])
        yaw = YAW+np.deg2rad(14)*amplitude*np.sin(angle)
        holder[3:] = Rotation.from_euler('z', yaw).as_quat(scalar_first=True)

    # Lift before translating. The foot meets the loose surface and follows
    # its highest point through the press, then clears the rim vertically.
    tool[:2] = park[:2]+(landing[:2]-park[:2])*(ease(t, 20.45, 22.05)-ease(t, 25.55, 27.05))
    tool[2] = park[2]+.115*(ease(t, 19.55, 20.95)-ease(t, 26.6, 27.95))


def cycle_camera(t):
    # One uninterrupted dolly shot. Keep the look-at point independent of the
    # free joints so neither a hand correction nor a camera cut can shake it.
    camera = np.array([352., -22., 1.15, .45, .0, 1.24])
    # Look across the transfer plane so the basket does not swing toward
    # the lens. Hold the shot until the holder is completely stationary.
    wide = (334, -25, .585, .379, .145, 1.139)
    for start, end, target in (
        (.05, 1.55, (352.7, -20, .545, .395, .15, 1.144)),
        (5.2, 6.95, (312, -16, .235, .389, .23, 1.173)),
        (9.85, 11.45, wide),
        (13.55, 14.95, (317, -12, .18, .403, .037, 1.19)),
        (17.85, 19.55, (305, -22, .365, .39, .012, 1.135)),
        (21.6, 23.45, (292, -14, .213, .405, .043, 1.107)),
        (24.5, 26.4, (308, -29, .38, .385, .005, 1.13)),
        (26.7, 28.85, (318, -53, .24, .405, .043, 1.073)),
    ):
        camera += (target-camera)*ease(t, start, end)
        if t < end:
            break
    return *camera[:3], camera[3:]


def pour_dose(ms, start):
    # Trigger one automatic grinder cycle (no robot to press the button).
    return min(1., max(0., (ms-start)/DOSE_MS))


def press_step(model, data, bed):
    """Use actual MuJoCo foot/node contacts, not an interpolated puck shape."""
    foot = model.geom('tamper_base').id
    first = model.geom('bed_0').id
    forces = np.zeros(7)
    wrench = np.empty(6)
    bed.indentation.fill(0.)
    for i, contact in enumerate(data.contact):
        if foot in contact.geom:
            j = sum(contact.geom)-foot-first
            if 0 <= j < len(forces):
                mj.mj_contactForce(model, data, i, wrench)
                forces[j] += wrench[0]
                bed.indentation[j] = max(bed.indentation[j], -contact.dist)
    bed.advance(forces)
    return forces.sum()


def cycle(model, bed, view):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    rest = data.joint('portafilter').qpos.copy()
    park = data.joint('tamper_free').qpos.copy()
    dock = data.geom('spout').xpos.copy()
    base = model.geom('basket_base')
    clearance = base.size[1]-base.pos[2]
    dock[2] = data.body('grinder').xpos[2]+TOP*.001+clearance
    landing = np.array([.415, .05, park[2]+clearance])
    level = Slerp([0, 1], Rotation.concatenate([Rotation.from_quat(rest[3:], scalar_first=True),
                                               Rotation.from_euler('z', YAW)]))
    path = transfer(rest, dock)
    press_z = None
    force = 0.
    for ms in range(0, 1000*DURATION, 10):
        t = ms/1000
        cycle_pose(data, t, path, dock, park, landing, level)
        dose = pour_dose(ms, POUR*1000)
        tool = data.joint('tamper_free').qpos
        approach = landing[2]+bed.surface().max() if press_z is None else press_z
        tool[2] += (approach-tool[2])*(ease(t, 21.78, 23.05)-ease(t, 24.65, 25.98))
        mj.mj_forward(model, data)
        basket = data.body('basket')
        bed.integrate(ms, dose, basket.xpos, basket.xmat.reshape(3, 3), data.site('dose_target').xpos)
        if 23050 <= ms < 24650:
            if press_z is None:
                press_z = tool[2]
            # Kinematic press with load feedback. Material still runs at 1 kHz.
            for _ in range(10):
                press_z -= .000013*np.clip((35.-force)/12., -.5, 1.)
                tool[2] = press_z
                bed.apply(model, dose)
                mj.mj_forward(model, data)
                force = press_step(model, data, bed)
        if ms % (1000//CYCLE_FPS) == 0:
            view.set(model, bed.surface(), dose, ms, bed.particles())
            shot(view, data, *cycle_camera(t))
            yield Image.fromarray(view.render())
    if not bed.bound or bed.lost > .02 or not bed.depth.all():
        raise ValueError('Incomplete tamp or excessive material loss')


def spill_pose(t, miss, grinder, mat_z):
    """Kinematic holder, separate from the training controller."""
    if miss:
        p = grinder + np.array([-.112*(1-smooth(t/1.1)), -.098, .155])
        rotation = Rotation.from_euler('z', .18)
    else:
        p = np.array([.36, .034, mat_z+.119])
        angle = np.pi*smooth((t-.55)/1.95)
        rotation = Rotation.from_euler('z', .28)*Rotation.from_rotvec(ALONG*angle)
    if not isinstance(rotation, Rotation):
        raise TypeError('Invalid holder rotation')
    return np.r_[p, rotation.as_quat(scalar_first=True)]


def spills(model, view):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    grinder = data.body('grinder').xpos.copy()
    mat_z = data.geom('mat').xpos[2]+model.geom('mat').size[2]
    chute = data.site('dose_target').xpos.copy()
    hidden = model.geom_bodyid == model.body('tamper').id
    model.geom_matid[hidden] = -1
    model.geom_rgba[hidden, 3] = 0
    for miss in (False, True):
        bed = BareStation.draw(17876001).material()
        # Fill under the spout and carry to the mat before the first shot.
        # In the second shot start the same dispenser off centre.
        start = 1150 if miss else -6500
        for ms in range(min(0, start), 5600 if miss else 3500, 10):
            pose = spill_pose(ms/1000, miss, grinder, mat_z)
            if ms < 0:
                pose[:3] += (chute-[0., 0., .003]-pose[:3])*(1-ease(ms, -2700, -300))
            data.joint('portafilter').qpos[:] = pose
            mj.mj_forward(model, data)
            dose = pour_dose(ms, start)
            basket = data.body('basket')
            bed.integrate(ms, dose, basket.xpos, basket.xmat.reshape(3, 3), chute)
            if ms < 0 or ms % STEP:
                continue
            view.set(model, bed.surface(), dose, ms, bed.particles())
            if miss:
                shot(view, data, 340, -16, .345, grinder+[-.018, -.038, .102])
            else:
                shot(view, data, 335, -27, .317, [.344, .012, mat_z+.073])
            yield Image.fromarray(view.render())
        if not np.isclose(bed.lost, 1.) or bed.h.any():
            raise ValueError('Incomplete spill')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['cycle', 'spills'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.partial'+args.output.suffix).exists():
        raise FileExistsError(args.output)
    model, bed = station()
    capacity = 4000 + (PACKETS*FLECKS if args.mode == 'spills' else 0)
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=capacity) as renderer:
        view = SurfaceView(renderer)
        if args.mode == 'cycle':
            encode(args.output, cycle(model, bed, view), fps=CYCLE_FPS)
        else:
            encode(args.output, spills(model, view))


if __name__ == '__main__':
    main()
