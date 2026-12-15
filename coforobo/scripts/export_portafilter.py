"""Export the portafilter meshes to a GLB preview."""
import numpy as np
import trimesh
import trimesh.exchange.gltf
import trimesh.visual
import trimesh.visual.material

from coforobo.paths import OUT
from coforobo.scene.tools.portafilter import COLORS, parts


def main() -> None:
    export = trimesh.Scene()
    for key, part in parts().items():
        mesh = part.copy().apply_scale(.001)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        mesh.visual.face_colors = np.rint(np.r_[COLORS[key], 1] * 255).astype(np.uint8)
        export.add_geometry(mesh, node_name=key, geom_name=key)

    def credit(tree: dict[str, dict[str, str]]) -> None:
        tree['asset']['copyright'] = (
            'Based on La Marzocco Home GS3 Espresso Machine by mvmvsvn, '
            'https://sketchfab.com/3d-models/59efee4d73ee415198eba03e0704d3f8 '
            '(levelled and resized grip and neck; new head, basket, screen and foot). '
            'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/')

    glb = trimesh.exchange.gltf.export_glb(export, tree_postprocessor=credit)
    target = OUT / 'models'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'bottomless.glb').write_bytes(glb)


if __name__ == '__main__':
    main()
