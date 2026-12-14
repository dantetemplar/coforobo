"""Convert the two pinned CC BY assets to material-separated MuJoCo meshes.

Source and modifications: README.md. Coordinates below are specific to these GLBs.
"""
from collections import defaultdict

import numpy as np
import trimesh

# The GS3 ships with an installed portafilter. Leave the group head empty.
PORTAFILTER = {
    "filter_metal_0", "filter_neck_metal_0", "porta_handle_aluminum_0",
    "Cap_2_2_aluminum_0", "Rounding_2_2_aluminum_0",
    "Cap_1_2_aluminum_0", "Rounding_1_2_aluminum_0",
}


def gs3(mesh, points):
    name = mesh.metadata["name"]
    if name in PORTAFILTER:
        return None
    # Y up, +X towards the barista. Centre XY on the group, Z on the counter.
    x, y, z = (points * .355).T
    mesh.vertices = np.column_stack((.3865 - x, z - .1605, y))
    if name.startswith(("case_L", "Cap_2_12_", "Cap_1_12_", "Cap_2_11_", "Cap_1_11_")):
        return "case"
    if name.startswith(("Cylinder_1_outer", "back_", "button_")):
        return "ivory"
    return {"metal": "chrome", "aluminum": "satin"}.get(mesh.visual.material.name, "trim")


def grinder(mesh, points):
    # Design frame: 430 mm tall, front in +Z. Lower the fork's upper plate
    # and shorten its posts to clear the deeper basket below the nozzle.
    x, y, z = (points * 430).T
    mat = mesh.visual.material.name
    if mat == "metal.001":
        fork = y < 120  # nozzle starts at 128 mm
        y[fork] -= 18 * np.clip((y[fork] - 76) / 24, 0, 1)
    mesh.vertices = np.column_stack((185 - z, 93.65 - x, y)) * (.58 / 430)
    return {
        "Glass": "hopper", "coffee": "beans", "black.001": "case",
        "siyah.altlk.001": "case", "grey.001": "case", "blue_light.001": "display",
    }.get(mat, "chrome")


def convert(folder):
    for key, transform in [("gs3", gs3), ("grinder", grinder)]:
        scene = trimesh.load_scene(folder / f"{key}.glb", process=False)
        origin, height = scene.bounds[0], scene.extents[1]
        groups = defaultdict(list)
        for mesh in scene.dump():
            group = transform(mesh, (mesh.vertices - origin) / height)
            if group:
                groups[group].append(mesh)
        for group, parts in groups.items():
            # Bake node transforms, batch the hundreds of individual beans,
            # and use MJCF colours instead of glTF PBR textures.
            mesh = trimesh.util.concatenate(parts)
            mesh.export(folder / f"{key}_{group}.obj", include_texture=False,
                        include_normals=False, include_color=False)
