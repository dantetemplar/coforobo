"""Independent triangle audit of visual meshes: equipment, tools and both wrists/hands."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.audit_cell import restore_domain
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays


def inspect(folder, stride=100):
    info = json.loads((folder/'result.json').read_text())
    if 'palm_share' in info:
        from experiments.common.press_cell import Station, VERSION
        meta = json.loads((folder/'initial.json').read_text())
        if meta['environment'] != VERSION:
            raise ValueError('Different press geometry')
        m, _ = Station.from_record(meta['domain']).build()
    else:
        m, _ = restore_domain(info).build()
    with np.load(folder/'world.npz') as w:
        q = w['qpos']
    return inspect_states(m,q,stride)


def inspect_states(m,q,stride=100):
    """Use exactly the supplied station version, with scratch solver data."""
    import fcl
    if not 1<=stride<=100 or not len(q) or q.shape!=(len(q),m.nq):
        raise ValueError('Invalid geometry sampling')
    d = mj.MjData(m)
    groups = {name: [] for name in ('hands', 'basket', 'tamper', 'station')}
    labels, objects = {}, {}
    for i in range(m.ngeom):
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH or m.geom_rgba[i, 3] == 0:
            continue
        body = m.body(m.geom_bodyid[i]).name
        if body in ('grinder', 'espresso'):
            group = 'station'
        elif body in ('basket', 'tamper'):
            group = body
        elif ('_hand_' in body or '_wrist_' in body) and m.geom_group[i] == 2:
            group = 'hands'
        else:
            continue
        vertices, faces = mesh_arrays(m, i)
        bvh = fcl.BVHModel()
        bvh.beginModel(len(vertices), len(faces))
        bvh.addSubModel(vertices, faces)
        bvh.endModel()
        label = m.mesh(m.geom_dataid[i]).name
        if label == 'rest_boot':
            group = m.geom(i).name
            groups[group] = []
        labels[id(bvh)] = label
        objects[i] = bvh
        groups[group].append(i)
    if not all(groups.values()):
        raise ValueError('Missing mesh group')
    hits = {}
    seats = {}
    samples = range(0, len(q), stride)
    for t in samples:
        d.qpos[:] = q[t]
        mj.mj_forward(m, d)
        managers, placed = {}, {}
        for name, ids in groups.items():
            tree = fcl.DynamicAABBTreeCollisionManager()
            placed[name] = [fcl.CollisionObject(objects[g], fcl.Transform(
                d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g])) for g in ids]
            tree.registerObjects(placed[name])
            tree.setup()
            managers[name] = tree
        # The perforated basket screen can contribute thousands of intersections.
        # Query each pad/object pair separately so those hits cannot hide other pairs.
        for pad in ('fork', 'fork_b'):
            if pad not in groups:
                continue
            contact = {m.geom(pad).id, m.geom('basket_base').id}
            supported = any(set(c.geom) == contact and -.0005 <= c.dist <= 0 for c in d.contact)
            pad_object = placed[pad][0]
            for group in ('basket', 'hands', 'tamper'):
                for g, obj in zip(groups[group], placed[group], strict=True):
                    if not fcl.collide(pad_object, obj, fcl.CollisionRequest(), fcl.CollisionResult()):
                        continue
                    label = labels[id(objects[g])]
                    key = pad+':'+label
                    if label in ('pf_screen', 'pf_basket_wall') and supported:
                        seats.setdefault(key, set()).add(t)
                    else:
                        hits.setdefault(key, set()).add(t)
        for a, b in [('hands', 'station'), ('basket', 'station'), ('tamper', 'station'), ('basket', 'tamper')]:
            result = fcl.CollisionData(request=fcl.CollisionRequest(num_max_contacts=10, enable_contact=True))
            managers[a].collide(managers[b], result, fcl.defaultCollisionCallback)
            for collision in result.result.contacts:
                key = ':'.join(sorted((labels[id(collision.o1)], labels[id(collision.o2)])))
                hits.setdefault(key, set()).add(t)
    report = dict(samples=len(samples), stride_ms=stride, groups={k: len(v) for k, v in groups.items()},
                  intersections={k: sorted(v) for k, v in hits.items()})
    if seats:
        report['supported_samples'] = {k: len(v) for k, v in seats.items()}
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--stride', type=int, default=100)
    args = p.parse_args()
    if not 1 <= args.stride <= 100:
        p.error('Choose a stride in 1..100 ms')
    report = inspect(args.folder, args.stride)
    save(args.folder/'clearance.json', report)
    print(report)
    raise SystemExit(int(bool(report['intersections'])))
