"""Contact geometry for Puck-3, revision 1. Do not change archived VLM/teacher models."""


from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import mujoco as mj
import numpy as np
import trimesh
from coforobo_h2 import resources as h2_resources
from scipy.spatial import ConvexHull

from coforobo.scene.tools import portafilter, tamper
from coforobo.types import JsonObject

VERSION = 'profile-hulls-1'


def bands(mesh: trimesh.Trimesh, axis: Sequence[float] | np.ndarray, cuts_mm: list[float]) -> Iterator[np.ndarray]:
    """Split the triangle surface along its length, including every sliced edge.

    A single hull bridges both the neck of the tamper and the groove of the
    portafilter. Each slab is convexified separately; its end faces are internal.
    """
    v = np.asarray(mesh.vertices)
    t = v @ np.asarray(axis, dtype=float)
    edges = mesh.edges_unique
    start, end = edges.T
    previous, left = -np.inf, np.empty((0, 3))
    for stop in [*(.001*np.array(cuts_mm)), np.inf]:
        mask = (np.minimum(t[start], t[end]) < stop) & (np.maximum(t[start], t[end]) > stop)
        a, b = edges[mask].T
        f = (stop-t[a])/(t[b]-t[a])
        right = v[a]+(v[b]-v[a])*f[:, None]
        points = np.vstack([left, v[(t >= previous) & (t <= stop)], right])
        keep = ConvexHull(points).vertices
        yield points[keep]
        previous, left = stop, right


@lru_cache(maxsize=32)
def pieces(key: str) -> tuple[np.ndarray, ...]:
    if key == 'handle':
        mesh = portafilter.parts()['handle'].copy().apply_scale(.001)
        return tuple(bands(mesh, portafilter.ALONG, [78, 82, 84, 89.7, 95.4, 101.1, 106.8, 110, 113, 116, 119, 163, 173]))
    if key == 'tamper':
        mesh = tamper.parts()['tamper_walnut']
        return tuple(bands(mesh, [0., 0., 1.], [22, 27, 32, 37, 42, 47, 52]))
    mesh = trimesh.load_mesh(h2_resources.G1_HAND_ASSETS/(key+'.STL'))
    axis = [0., -1. if key.startswith('left') else 1., 0.] if 'thumb' in key else [1., 0., 0.]
    return tuple(bands(mesh, axis, [12, 21, 33, 42] if 'thumb_1' in key else [9, 17, 26]))


class GeomOptions(TypedDict):
    contype: int
    conaffinity: int
    priority: int
    condim: int
    friction: list[float]
    solref: list[float]
    solimp: list[float]


def add_parts(spec: mj.MjSpec, body: mj.MjsBody, key: str, prefix: str, contact: GeomOptions) -> None:
    for i, v in enumerate(pieces(key)):
        name = f'{prefix}_{i}'
        spec.add_mesh(name=name, uservert=v.ravel().tolist())
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, density=0.,
                      rgba=[0., 0., 0., 0.], group=3, **contact)


def contact_options(geom: mj.MjsGeom) -> GeomOptions:
    return GeomOptions(
        contype=int(geom.contype), conaffinity=int(geom.conaffinity),
        priority=int(geom.priority), condim=int(geom.condim),
        friction=[float(v) for v in geom.friction], solref=[float(v) for v in geom.solref],
        solimp=[float(v) for v in geom.solimp])


def install(spec: mj.MjSpec, sides: Sequence[str] = ('left', 'right')) -> None:
    for side in sides:
        # The thumb hinge meshes into the palm at its pivot. Exclude only the
        # robot's own mating links, never a hand/tool or finger/tool pair.
        spec.add_exclude(bodyname1=f'{side}_hand_mount', bodyname2=f'{side}_hand_thumb_1_link')
        for link in ('thumb_1', 'thumb_2', 'middle_1', 'index_1'):
            name = f'{side}_hand_{link}_link'
            body = spec.body(name)
            original, = [g for g in body.geoms if g.contype]
            options = contact_options(original)
            spec.delete(original)
            add_parts(spec, body, name, 'shell_'+name, options)
            if name == 'right_hand_index_1_link':
                # The contact-vector sensor is at the distal button pad.
                list(body.geoms)[-1].name = 'finger_pad'
    if 'left' in sides:
        handle = spec.geom('handle')
        add_parts(spec, spec.body('basket'), 'handle', 'sleeve', contact_options(handle))
        handle.contype = handle.conaffinity = 0
    if 'right' in sides:
        add_parts(spec, spec.body('tamper'), 'tamper', 'wood', contact_options(spec.geom('tamper_knob')))
        # Preserve the calibrated mass/inertia, not the old collision primitives.
        for key in ('tamper_neck', 'tamper_knob'):
            spec.geom(key).contype = spec.geom(key).conaffinity = 0


def refined_record(info: JsonObject) -> bool:
    if 'contact_geometry' not in info:
        return False
    if info['contact_geometry'] != VERSION:
        raise ValueError('Unknown contact geometry')
    return True


def load(folder: Path) -> JsonObject:
    result = {}
    for side in ('left', 'right'):
        with np.load(folder/side/'policy.npz') as data:
            if str(data['version']) != VERSION or str(data['side']) != side:
                raise ValueError('Policy/geometry mismatch')
            action = data['action']
            if action.shape != (10,) or not np.isfinite(action).all():
                raise ValueError('Bad hand policy')
            result[side] = action
    return result


def group(name: str) -> str:
    if name.startswith('sleeve_'):
        return 'handle'
    if name.startswith('wood_'):
        return 'tamper_knob'
    return name
