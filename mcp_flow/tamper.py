"""EDO Barista 615753-inspired tamper. Dimensions and reference: docs/sources.md."""
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator

VERSION = 'walnut-flat-58-v1'
RADIUS = .029
WALNUT = (.39, .18, .085)


@lru_cache(maxsize=1)
def parts():
    """Lathe profiles in mm, measured from the tamping face. Return Z-up meshes in m."""
    base = [(0, 0), (28.6, 0), (29, .4), (29, 10.5), (28.7, 11.1),
            (27.8, 11.6), (16, 16), (14, 16.4), (0, 16.4), (0, 0)]
    z, radius = np.array([(16.4, 14), (18, 14.2), (24, 12.2), (32, 11.2), (39, 11.7),
                          (46, 14), (54, 19.3), (59, 21), (65, 21.3), (71, 20.7),
                          (76, 18.8), (81, 14.4), (84, 9.5), (85.6, 4.5), (86, 0)]).T
    height = np.linspace(z[0], z[-1], 72)
    handle = np.vstack(([0, z[0]], np.column_stack((PchipInterpolator(z, radius)(height), height)), [0, z[0]]))
    return {name: trimesh.creation.revolve(np.asarray(profile)*.001, sections=64)
            for name, profile in [('tamper_steel', base), ('tamper_walnut', handle)]}


def add_to_scene(spec):
    mat = spec.geom('mat')
    # Far edge, clear of the randomized holder and the approach from the robot.
    xy = mat.pos[:2] + [.120, .008]
    body = spec.worldbody.add_body(name='tamper', pos=[*xy, mat.pos[2]+mat.size[2]])
    body.add_freejoint(name='tamper_free')
    spec.add_material(name='walnut', rgba=[*WALNUT, 1], specular=.32, shininess=.48)
    for name, mesh in parts().items():
        spec.add_mesh(name=name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name,
                      material='steel' if name == 'tamper_steel' else 'walnut',
                      contype=0, conaffinity=0, density=0.)
    # Approximate mass distribution: heavy flat foot, narrow neck and round knob.
    hidden = dict(contype=1, conaffinity=3, rgba=[0, 0, 0, 0])
    body.add_geom(name='tamper_base', type=mj.mjtGeom.mjGEOM_CYLINDER, size=[RADIUS, .006, 0],
                  pos=[0, 0, .006], mass=.250, **hidden)
    body.add_geom(name='tamper_neck', type=mj.mjtGeom.mjGEOM_CYLINDER, size=[.012, .021, 0],
                  pos=[0, 0, .033], mass=.014, **hidden)
    body.add_geom(name='tamper_knob', type=mj.mjtGeom.mjGEOM_SPHERE, size=[.021, 0, 0],
                  pos=[0, 0, .065], mass=.030, **hidden)


if __name__ == '__main__':
    export = trimesh.Scene()
    for name, part in parts().items():
        mesh = part.copy()
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2, [1, 0, 0]))
        steel = name == 'tamper_steel'
        color = (.73, .77, .79) if steel else WALNUT
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[*color, 1.], metallicFactor=.8 if steel else 0., roughnessFactor=.4))
        export.add_geometry(mesh, node_name=name, geom_name=name)
    target = Path(__file__).resolve().parents[1]/'out'/'models'
    target.mkdir(parents=True, exist_ok=True)
    export.export(target/'tamper.glb')
