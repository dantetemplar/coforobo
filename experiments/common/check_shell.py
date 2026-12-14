"""Independent geometry audit: FCL triangles and libigl signed samples, no convex contact hulls."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.powder import Batch, Powder
from experiments.common.tamp_scene import scene
from experiments.common.tool_geometry import group, refined_record


def mesh_arrays(model, geom):
    mesh = model.mesh(model.geom_dataid[geom])
    start, size = mesh.vertadr.item(), mesh.vertnum.item()
    v = model.mesh_vert[start:start+size].astype(np.float64)
    start, size = mesh.faceadr.item(), mesh.facenum.item()
    return v, model.mesh_face[start:start+size].astype(np.int64)


def measure(folder, times, *, include_initial=False):
    import fcl
    import igl
    info = json.loads((folder/'result.json').read_text())
    press = None
    if 'palm_share' in info:
        from experiments.common.press_cell import PressCell, Station, VERSION
        meta = json.loads((folder/'initial.json').read_text())
        if meta['environment'] != VERSION:
            raise ValueError('Expected the current press model')
        domain = Station.from_record(meta['domain'])
        model, powder = domain.build()
        press = PressCell(domain, model, powder, model.qpos0)
    elif 'domain' in info:
        from experiments.common.cell import Domain
        model, powder = Domain(**dict(info['domain'], batch=Batch(**info['batch']),
                                     peaks=info['domain'].get('peaks', False))).build()
    else:
        powder = Powder(Batch(**info['batch']))
        model = scene(np.array(info['scene']), powder=powder, refined=refined_record(info))
    data = mj.MjData(model)
    with np.load(folder/'world.npz') as src:
        log = {k: src[k] for k in ('qpos', 'qvel', 'ctrl', 'depth', 'dose', 'grip_n', 'right_n', 'park_n', 'tamp_n')}
        if press is not None:
            powder.h = src['loose']
            powder.initial = src['initial_height']
            powder.fill = 1.
            powder.lost = float(src['spill'])
            if include_initial:
                if powder.lost!=0.:
                    raise ValueError('Need intermediate spill records for a changing payload')
                fields = src['fields']
                log['initial'] = src['initial_height']
    triangles = {}

    def obj(g):
        if g not in triangles:
            v, f = mesh_arrays(model, g)
            bvh = fcl.BVHModel()
            bvh.beginModel(len(v), len(f))
            bvh.addSubModel(v, f)
            bvh.endModel()
            triangles[g] = (bvh, v, f)
        pose = fcl.Transform(data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g])
        return fcl.CollisionObject(triangles[g][0], pose)

    rows = []
    for i in times:
        if press is not None:
            if include_initial:
                from experiments.common.bed import FLOOR
                if i%100:
                    raise ValueError('Use recorded surface exposures for whole-cycle review')
                fill = float(log['dose'][i-1]) if i else 0.
                powder.fill = fill
                if fill<1.:
                    powder.h = fields[i//100]-FLOOR
                    powder.update_heights()
                else:
                    powder.initial = log['initial']
            else:
                if log['dose'][max(i-1, 0)] != 1.:
                    raise ValueError('For palm review select frames after the dose')
                fill = 1.
            press.payload()
            powder.depth = log['depth'][max(i-1,0) if include_initial else i]
            powder.bound = bool(powder.depth.any())
            powder.apply(model, fill)
        elif 'domain' not in info:
            powder.depth = log['depth'][i]
            powder.apply(model, log['dose'][max(i-1, 0)])
        data.qpos[:], data.qvel[:], data.ctrl[:] = log['qpos'][i], log['qvel'][i], log['ctrl'][i]
        mj.mj_forward(model, data)
        for side, key, surface in [('left', 'handle', 'handle'), ('right', 'tamper_knob', 'tamper_walnut')]:
            g = model.geom(surface).id
            points = {}
            for j, c in enumerate(data.contact):
                for a, b in [c.geom, c.geom[::-1]]:
                    if group(model.geom(a).name) != key:
                        continue
                    link = model.body(model.geom_bodyid[b]).name
                    if not link.startswith(side+'_hand_'):
                        continue
                    force = np.zeros(6)
                    mj.mj_contactForce(model, data, j, force)
                    if force[0] > 0:
                        points[link] = points.get(link, 0.)+force[0]
            for link, normal in points.items():
                body = model.body(link)
                vis, = [j for j in range(body.geomadr.item(), body.geomadr.item()+body.geomnum.item())
                        if model.geom_group[j] == 2]
                # Triangle-to-triangle separation; zero also includes intersections.
                gap = fcl.distance(obj(vis), obj(g), fcl.DistanceRequest(), fcl.DistanceResult())
                # For overlap, sample the actual visual finger vertices in the
                # tool frame; not an exact continuous maximum penetration depth.
                v = triangles[vis][1]
                local = (v @ data.geom_xmat[vis].reshape(3, 3).T + data.geom_xpos[vis]-data.geom_xpos[g])
                local = local @ data.geom_xmat[g].reshape(3, 3)
                _, mesh, faces = triangles[g]
                distance = igl.signed_distance(local, mesh, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
                inside = -float(distance.min())
                if press is not None and link == 'right_hand_mount':
                    # The palm has large flat facets. Also sample the much denser wood vertices.
                    reverse = igl.signed_distance(mesh, local, triangles[vis][2], igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
                    inside = max(inside, -float(reverse.min()))
                rows.append(dict(ms=int(i), side=side, link=link, normal_N=float(normal),
                                 gap_mm=max(0., float(1000*gap)), inside_mm=max(0., 1000*inside)))
    result = dict(record=str(folder), samples=list(times), contacts=rows)
    for side in ('left', 'right'):
        loaded = [r for r in rows if r['side'] == side and r['normal_N'] > .5]
        if loaded:
            result[side] = dict(count=len(loaded), max_gap_mm=max(x['gap_mm'] for x in loaded),
                                max_inside_mm=max(x['inside_mm'] for x in loaded))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-initial',action='store_true')
    parser.add_argument('--times', type=int, nargs='+', default=[5600, 13000, 22000, 28000, 35000, 37500,
                                                                38500, 39100, 40160, 41200, 43000])
    args = parser.parse_args()
    result = measure(args.folder,args.times,include_initial=args.include_initial)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result.get('left'), result.get('right'))
