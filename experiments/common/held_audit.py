"""Post-hoc cross-hand triangle clearance and continuous grip audit. No rollout or control."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.check_shell import mesh_arrays
from experiments.common.cell_teacher import save
from experiments.common.held_press import VERSION
from experiments.common.press_cell import Station


def clearance(m, q, first, period=50):
    import fcl
    d = mj.MjData(m)
    groups = []
    for side in ('left', 'right'):
        shapes = {}
        for g in range(m.ngeom):
            link = m.body(m.geom_bodyid[g]).name
            if (m.geom_group[g] not in (1, 2) or not link.startswith((side+'_hand_', side+'_wrist_')) or
                    m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH):
                continue
            vertices, faces = mesh_arrays(m, g)
            bvh = fcl.BVHModel()
            bvh.beginModel(len(vertices), len(faces))
            bvh.addSubModel(vertices, faces)
            bvh.endModel()
            shapes[g] = bvh
        if len(shapes) != 11:
            raise ValueError('Expected eight hand and three wrist meshes per side')
        groups.append(shapes)
    samples = range(first, len(q), period)
    distances = []
    for t in samples:
        d.qpos[:] = q[t]
        mj.mj_fwdPosition(m, d)
        trees = []
        for shapes in groups:
            tree = fcl.DynamicAABBTreeCollisionManager()
            tree.registerObjects([fcl.CollisionObject(mesh, fcl.Transform(
                d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g])) for g, mesh in shapes.items()])
            tree.setup()
            trees.append(tree)
        data = fcl.DistanceData()
        trees[0].distance(trees[1], data, fcl.defaultDistanceCallback)
        distances.append(data.result.min_distance*1000.)
    if not np.isfinite(distances).all() or not 0 < min(distances) < 1000:
        raise ValueError('Invalid separation or hand collision')
    return dict(period_ms=period, samples=len(samples), min_mm=float(min(distances)),
                at_ms=samples[int(np.argmin(distances))], meshes=[len(g) for g in groups])


def inspect(folder):
    meta = json.loads((folder/'initial.json').read_text())
    r = json.loads((folder/'result.json').read_text())
    if meta['holder_mode'] != VERSION or not r['success']:
        raise ValueError('Expected a complete held press')
    m, _ = Station.from_record(meta['domain']).build()
    with np.load(folder/'world.npz') as w:
        q = w['qpos']
        first = int(np.flatnonzero(q[:, 55] > q[0, 55]+.003)[0])
        g = w['grip_n'][first:]
        active = w['tool_forces'][:, 2, 2] > .5
        if (g.shape != (len(q)-first, 3) or not np.isfinite(g).all() or (g <= .5).any()
                or (w['heel_n'][active] <= .1).any() or (w['base_n'][active] <= .5).any()):
            raise ValueError('Grip or support lost')
        np.testing.assert_array_equal(g.min(0), r['hold']['digit_min_N'])
    return dict(samples=len(g), grip_min_N=g.min(0).tolist(), gaps_ms=0,
                hand_clearance=clearance(m, q, meta['stages']['turn']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = inspect(args.folder)
    save(args.folder/'hands_wrists.json', result)
    print(result)
