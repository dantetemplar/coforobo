"""A fixed-height, open portafilter rest for the hand-supported H2 grinding task.

Original shapes, in mm in the grinder frame: operator at -X, mount face at
X=49.74. The working edge is the actual convex mesh, not a second proxy.
"""


from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import mujoco as mj
import numpy as np
import trimesh

from coforobo.paths import DATA

EQUIPMENT = DATA / "equipment"

LEGACY = 'straight-adapter'
LONG = 'open-fork-1'
VERSION = 'open-fork-2'
TOP = 126.
SPACING = 40.


@lru_cache(maxsize=1)
def upper_chrome() -> tuple[np.ndarray, np.ndarray]:
    """Remove the donor fork, lower shelf, posts and screws. Do not edit the source OBJ."""
    mesh = trimesh.load_mesh(EQUIPMENT/'grinder_chrome.obj', process=False)
    z = mesh.vertices[mesh.faces, 2]
    below = z.max(1) < .150
    if not below.any() or below.all() or z[~below].min() < .170 or z[below].max() > .130:
        raise ValueError('Unexpected chrome layout: cannot separate the original fork')
    mesh.update_faces(~below)
    mesh.remove_unreferenced_vertices()
    return mesh.vertices.ravel(), mesh.faces.ravel()


def rounded(length: float, width: float, thickness: float, radius: float, bevel: float) -> np.ndarray:
    """Convex rounded rectangle with chamfered top and bottom; local Z is thickness."""
    corners = np.arange(4)*np.pi/2
    points = []
    for z, inset in [(-thickness/2, bevel), (-thickness/2+bevel, 0),
                     (thickness/2-bevel, 0), (thickness/2, bevel)]:
        for start in corners:
            angles = start+np.linspace(0, np.pi/2, 9)
            xy = np.column_stack((np.cos(angles), np.sin(angles)))*(radius-inset)
            centre = np.sign([np.cos(start+np.pi/4), np.sin(start+np.pi/4)])
            xy += centre*([length/2-radius, width/2-radius])
            points.append(np.column_stack((xy, np.full(len(xy), z))))
    return .001*np.unique(np.vstack(points).round(7), axis=0)


def install(spec: mj.MjSpec, version: str=VERSION) -> None:
    if version not in (LONG, VERSION):
        raise ValueError('Unknown rest revision')
    # The long prototype projected past the front of the basket into H2's
    # initial finger sweep. Shorten only the free ends, not the rear attachment.
    trim = 11. if version == VERSION else 0.
    chrome = spec.mesh('grinder_chrome')
    chrome.file = ''
    upper_v, upper_f = upper_chrome()
    chrome.uservert, chrome.userface = upper_v.tolist(), upper_f.tolist()
    grinder = spec.body('grinder')
    spec.add_material(name='fork_grip', rgba=[.082, .092, .107, 1.], specular=.25, shininess=.28)
    spec.add_material(name='fork_steel', rgba=[.46, .495, .54, 1.], specular=.88, shininess=.55)
    spec.add_material(name='fork_mount', rgba=[.175, .194, .221, 1.], specular=.44, shininess=.37)
    for key, dims in [('boot', (82-trim, 13, 3.8, 6.5, .65)), ('blade', (79-trim, 12, 2.8, 6, .55)),
                      ('flange', (66, 65, 5, 6, .8)), ('bridge', (46, 58, 4, 4, .55)),
                      ('slot', (24, 9, .8, 4.5, .15))]:
        spec.add_mesh(name='rest_'+key, uservert=rounded(*dims).ravel().tolist())

    def solid(name: str, key: str, xyz: Sequence[float], material: str,
          quat: tuple[float, float, float, float] = (1., 0., 0., 0.)) -> None:
        grinder.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname='rest_'+key,
                         pos=(np.array(xyz)*.001).tolist(), quat=list(quat), material=material, density=0.,
                         contype=1, conaffinity=3, group=0)

    # Black rounded non-slip covers above slim metal cantilevers. The gap stays
    # open to the operator; neither a floor nor a plate spans it under the basket.
    for name, sign in [('fork', 1), ('fork_b', -1)]:
        if name == 'fork':
            spec.delete(spec.geom(name))
        y = sign*SPACING/2
        solid(name, 'boot', [2+trim/2, y, TOP-1.9], 'fork_grip')
        solid(name+'_blade', 'blade', [3.5+trim/2, y, TOP-5.2], 'fork_steel')

    # Backplate and carrier seated against the casting. Height is fixed for this
    # basket; the slot and screw illustrate the mount, not an actuated joint.
    vertical = (.5**.5, 0., -.5**.5, 0.)
    solid('fork_flange', 'flange', [47.5, 0, 115], 'fork_mount', vertical)
    solid('fork_bridge', 'bridge', [43, 0, 118], 'fork_steel', vertical)
    solid('fork_slot', 'slot', [40.9, 0, 111], 'fork_grip', vertical)
    for key, x, radius, half, material in [('washer', 40.1, 7., .75, 'fork_mount'),
                                          ('head', 37.9, 5., 1.5, 'fork_steel')]:
        grinder.add_geom(name='fork_'+key, type=mj.mjtGeom.mjGEOM_CYLINDER, quat=vertical,
                         pos=[x*.001, 0., .109], size=[radius*.001, half*.001, 0.],
                         material=material, density=0., contype=1, conaffinity=3)
    # Recess detail is flush with the bolt; the bolt itself carries collision.
    grinder.add_geom(name='fork_socket', type=mj.mjtGeom.mjGEOM_CYLINDER, quat=vertical,
                     pos=[.03639, 0., .109], size=[.0023, .00004, 0.],
                     material='fork_grip', density=0., contype=0, conaffinity=0)
