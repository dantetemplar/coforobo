"""Export the tamper meshes to a GLB preview."""
import numpy as np
import trimesh
import trimesh.exchange.gltf
import trimesh.visual
import trimesh.visual.material

from coforobo.paths import OUT
from coforobo.scene.tools.tamper import WALNUT, parts


def main() -> None:
    export = trimesh.Scene()
    for name, part in parts().items():
        mesh = part.copy()
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        steel = name == 'tamper_steel'
        color = (.73, .77, .79) if steel else WALNUT
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[*color, 1.], metallicFactor=.8 if steel else 0., roughnessFactor=.4))
        export.add_geometry(mesh, node_name=name, geom_name=name)
    target = OUT / 'models'
    target.mkdir(parents=True, exist_ok=True)
    export.export(target / 'tamper.glb')


if __name__ == '__main__':
    main()
