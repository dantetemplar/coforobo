"""Bottomless 58 mm simulation accessory, not manufacturer CAD. See docs/sources.md.

The grip and neck derive from mvmvsvn's La Marzocco Home GS3 (CC BY 4.0).
All construction dimensions are mm in the MJCF basket frame, converted to m on export.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TypedDict

import mujoco as mj
import numpy as np
import trimesh
import trimesh.exchange.gltf
import trimesh.visual
import trimesh.visual.material
from scipy.spatial import Delaunay

from coforobo.paths import DATA
from coforobo.scene.equipment import PORTAFILTER
from coforobo.scene.replay_sensors import scene_spec

from . import tamper

EQUIPMENT = DATA / "equipment"

# Shallow 18 g basket, (radius, z) in mm. The mesh, coffee renderer and
# diagnostic cross-section must agree on the shoulder and screen radii.
SHOULDER = (29.5, -21.8)
SCREEN_EDGE = (26.8, -25.35)
BASKET_WALL = ((26.8, -26.), (27.5, -26.), (28.3, -25.), (30., -22.),
               (30., -3.4), (34., -3.4), (35., -2.5), (34., -1.5),
               (30., -1.5), (29.5, -2.), SHOULDER, (27.8, -24.8),
               SCREEN_EDGE)


class HiddenGeom(TypedDict):
    contype: int
    conaffinity: int
    rgba: list[float]


class GeomOptions(TypedDict, total=False):
    contype: int
    conaffinity: int
    density: float
    priority: int
    friction: list[float]
    condim: int
    solref: list[float]
    solimp: list[float]


VERSION = 'bottomless-58-heel-v1'
SOURCE = EQUIPMENT/'gs3.glb'
ALONG = np.array([-1., -1., 0.])/np.sqrt(2)
ACROSS = np.array([1., -1., 0.])/np.sqrt(2)
COLORS = {'holder': (.53, .57, .61), 'basket_wall': (.76, .79, .82),
          'screen': (.45, .48, .50), 'stem': (.61, .65, .68),
          'handle': (.18, .115, .072), 'heel': (.065, .075, .085)}


def grip() -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Reorient the installed handle from the pinned GLB, including both rounded caps."""
    src = trimesh.load_scene(SOURCE, process=False)
    parts: dict[str, trimesh.Trimesh] = {}
    for m in src.dump():
        name = m.metadata.get('name')
        if isinstance(m, trimesh.Trimesh) and isinstance(name, str) and name in PORTAFILTER:
            parts[name] = m
    parts.pop('filter_metal_0')  # replace the original solid head
    neck = parts.pop('filter_neck_metal_0')
    handle = trimesh.util.concatenate(list(parts.values()))
    if not isinstance(handle, trimesh.Trimesh):
        raise TypeError('Expected concatenated handle mesh')
    # Source is Y-up; level its 15 degree downward grip so that a rear foot fits.
    a = np.deg2rad(15)
    basis = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    for mesh, start, end in [(handle, 69, 191), (neck, 33, 72)]:
        xyz = ((mesh.vertices-src.bounds[0])*355/src.extents[1]) @ basis
        t, up, side = (xyz - (xyz.max(0)+xyz.min(0))/2).T
        r = (start+end)/2 + t*(end-start)/np.ptp(t)
        z = up + (8 if mesh is handle else np.interp(r, [start, end], [0, 8]))
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError('Expected a triangle mesh part')
        mesh.vertices = r[:, None]*ALONG - side[:, None]*ACROSS + z[:, None]*[0, 0, 1]
        mesh.visual = trimesh.visual.ColorVisuals(mesh)
        mesh.merge_vertices(merge_tex=True, merge_norm=True)  # weld the GLB material seams
    return handle, neck


def ring(profile: Sequence[tuple[float, float]] | np.ndarray) -> trimesh.Trimesh:
    return trimesh.creation.revolve([*profile, profile[0]], sections=96)


def screen() -> trimesh.Trimesh:
    """Perforated steel floor, open through the holder below. No simulated fluid."""
    def circle(n: int, radius: float) -> np.ndarray:
        angles = np.arange(n)*2*np.pi/n
        return radius*np.column_stack((np.cos(angles), np.sin(angles)))

    centres = np.vstack([circle(6*i, i*2.1) for i in range(1, 13)])
    holes = (centres[:, None, :] + circle(8, .36)).reshape(-1, 2)
    xy = np.vstack([holes, circle(96, 26.8)])
    triangles = Delaunay(xy).simplices
    # Each hole owns eight consecutive vertices; remove its interior triangles.
    faces = triangles[np.ptp(triangles//8, axis=1) != 0]
    return trimesh.creation.extrude_triangulation(xy, faces, .65).apply_translation([0, 0, -26])


@lru_cache(maxsize=1)
def parts() -> dict[str, trimesh.Trimesh]:
    handle, neck = grip()
    holder = ring([(31, -18), (34, -18), (35, -17), (35, 3), (38, 5), (39, 6),
                   (39, 9), (38, 10), (31, 10)])
    ears = [trimesh.creation.box([16, 8, 5]).apply_translation([0, s*37, 3]) for s in (-1, 1)]
    wall = ring([(26.8, -26), (27.5, -26), (28.3, -25), (29.8, 9), (31, 10),
                 (34, 10), (35, 11), (34, 12), (30, 12), (29, 11), (27.3, -25.35), (26.8, -25.35)])
    # A short rubber boot reaches into the grip. Same ground plane as the filter floor.
    foot = ring([(0, -26), (11, -26), (12, -25), (12, -22), (9, -19), (7, 4), (0, 4)])
    foot.apply_translation(175*ALONG)
    return dict(holder=trimesh.util.concatenate([holder, *ears]), basket_wall=wall,
                screen=screen(), handle=handle, stem=neck, heel=foot)


def scene(*, with_tamper: bool = True, fork: str | None = None) -> mj.MjModel:
    spec = build_spec(with_tamper=with_tamper)
    if fork is not None:
        from coforobo.scene.grinder_fork import install as install_fork
        install_fork(spec, fork)
    return spec.compile()


def build_spec(*, with_tamper: bool = True) -> mj.MjSpec:
    """Share the bottomless assembly without modifying the original pickup XML."""
    spec = scene_spec()
    install(spec, with_tamper=with_tamper)
    return spec


def install(spec: mj.MjSpec, *, with_tamper: bool = True) -> None:
    """Use exactly these accessories in the complete scene and isolated hand rigs."""
    body = spec.body('basket')
    for geom in list(body.geoms):
        if geom.name != 'grounds':
            spec.delete(geom)
    contact: GeomOptions = {'contype': 2, 'conaffinity': 1, 'density': 0.}
    for name, mesh in parts().items():
        spec.add_mesh(name='pf_'+name, uservert=(mesh.vertices*.001).ravel().tolist(), userface=mesh.faces.ravel().tolist(),
                      inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        # Mesh collisions use convex hulls. Never let a hull cap the hollow basket.
        options: GeomOptions = {'contype': 0, 'conaffinity': 0, 'density': 0.}
        if name in ('handle', 'stem', 'heel'):
            options = contact.copy()
        if name == 'handle':
            options.update(priority=2, friction=[1.8, .008, .004], condim=6,
                           solref=[.004, 1.], solimp=[.95, .99, .0002, .5, 2.])
        pos = np.zeros(3)
        if name == 'heel':
            # Keep the heel frame available for station pose estimation.
            pos = .175*ALONG
            spec.mesh('pf_heel').refpos = pos
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname='pf_'+name, pos=pos.tolist(),
                      rgba=[*COLORS[name], 1.], **options)
    hidden: HiddenGeom = {'contype': 2, 'conaffinity': 1, 'rgba': [0., 0., 0., 0.]}
    body.add_geom(name='basket_base', type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, -.025675],
                  size=[.0275, .000325, 0], **hidden)
    # Ring segments leave the 58 mm opening clear for physics as well as rendering.
    for i in range(24):
        angle = i*2*np.pi/24
        body.add_geom(name='rim' if i == 0 else f'rim_{i}', type=mj.mjtGeom.mjGEOM_BOX,
                      pos=[.032*np.cos(angle), .032*np.sin(angle), -.003],
                      quat=[np.cos(angle/2), 0., 0., np.sin(angle/2)], size=[.003, .0046, .015], **hidden)
    for sign in (-1, 1):
        body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=[0, sign*.037, .003],
                      size=[.008, .004, .0025], **hidden)
    if with_tamper:
        tamper.add_to_scene(spec)
