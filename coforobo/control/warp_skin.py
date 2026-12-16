"""Device projection of elliptic MJWarp 4.1 contacts onto the Dex3 patches."""
from typing import TYPE_CHECKING, Any

import numpy as np

# Warp's kernel DSL overloads array indexing and tid() at compile time.
if TYPE_CHECKING:
    wp: Any = None
else:
    import warp as wp

from coforobo.control.dex3 import MAX_N, THRESHOLD_N


@wp.func
def _weight(center: wp.vec3, face: wp.vec3, radius2: float, point: wp.vec3, normal: wp.vec3):
    delta = center - point
    d2 = wp.dot(delta, delta)
    cosine = wp.dot(face, normal)
    if d2 < radius2 and cosine > 0.15:
        return wp.exp(-d2 / (2.0 * 0.007 * 0.007)) * cosine
    return 0.0


@wp.kernel
def _deposit(nacon: wp.array[int], world: wp.array[int], geom: wp.array[wp.vec2i],
             address: wp.array2d[int], force: wp.array2d[float], pos: wp.array[wp.vec3],
             frame: wp.array[wp.mat33], xpos: wp.array2d[wp.vec3], xquat: wp.array2d[wp.quat],
             patches: wp.array[wp.vec3i], centers: wp.array[wp.vec3], faces: wp.array[wp.vec3],
             radius2: wp.array[float], output: wp.array2d[float]):
    i, side = wp.tid()
    if i >= nacon[0]:
        return
    g = geom[i][side]
    if g < 0 or address[i, 0] < 0:
        return
    patch = patches[g]
    if patch[2] == 0:
        return
    w = world[i]
    load = force[w, address[i, 0]]
    if load <= 0.0:
        return
    body = patch[0]
    q = xquat[w, body]
    # MuJoCo stores wxyz; Warp rotation operators consume xyzw.
    rot = wp.quat(q[1], q[2], q[3], q[0])
    point = wp.quat_rotate_inv(rot, pos[i] - xpos[w, body])
    normal = wp.quat_rotate_inv(rot, frame[i][0] * (1.0 - 2.0 * float(side)))
    total = float(0.0)
    for j in range(patch[1], patch[1] + patch[2]):
        total += _weight(centers[j], faces[j], radius2[j], point, normal)
    if total > 0.0:
        for j in range(patch[1], patch[1] + patch[2]):
            value = load * _weight(centers[j], faces[j], radius2[j], point, normal) / total
            wp.atomic_add(output, w, j, value)


@wp.kernel
def _readout(output: wp.array2d[float], threshold: float, maximum: float):
    w, j = wp.tid()
    load = output[w, j]
    output[w, j] = wp.where(load < threshold, 0.0, wp.min(load, maximum))


class Projection:
    def __init__(self, skin, sim):
        self.data = sim.wp_data
        self.device = sim.wp_device
        patches = np.zeros((skin.model.ngeom, 3), dtype=np.int32)
        centers, faces = np.zeros((2, 66, 3), dtype=np.float32)
        radii = np.zeros(66, dtype=np.float32)
        for geom, (body, patch) in skin.by_geom.items():
            start = patch.side * 33 + patch.start
            count = len(patch.centers)
            span = slice(start, start + count)
            patches[geom] = body, start, count
            centers[span], faces[span], radii[span] = patch.centers, patch.normals, patch.radius**2
        with wp.ScopedDevice(self.device):
            self.args = [wp.array(patches, dtype=wp.vec3i), wp.array(centers, dtype=wp.vec3),
                         wp.array(faces, dtype=wp.vec3), wp.array(radii, dtype=float)]
            self.output = wp.zeros((self.data.nworld, 66), dtype=float)

    def project(self):
        """Aliased until next call. Use the simulation stream; check overflow at rollout boundary."""
        d = self.data
        c = d.contact
        with wp.ScopedDevice(self.device):
            self.output.zero_()
            wp.launch(_deposit, (d.naconmax, 2), inputs=[d.nacon, c.worldid, c.geom, c.efc_address,
                      d.efc.force, c.pos, c.frame, d.xpos, d.xquat, *self.args, self.output])
            wp.launch(_readout, self.output.shape, inputs=[self.output, THRESHOLD_N, MAX_N])
        return self.output
