"""Matched reset views, portable mesh and passive contact audit for BareStation."""


from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

import mujoco as mj
import numpy as np
import trimesh
import trimesh.exchange.gltf
import trimesh.visual
from PIL import Image
from scipy.spatial.transform import Rotation

from coforobo.audit.check_shell import mesh_arrays
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.env.bed import Bed
from coforobo.env.press_cell import Station
from coforobo.policy.pickup_bc import park
from coforobo.teacher.held_press import HeldCell
from coforobo.types import JsonObject
from coforobo.util import load, save


def start(model: mj.MjModel, bed: Bed, domain: BareStation | Station,
          plant: Callable[..., BareCell]) -> BareCell:
    initial = park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()] = .82
    cell = plant(domain,model,bed,initial)
    for _ in range(500):
        error = cell.step(initial)
        if error:
            raise ValueError(error)
    if np.any(cell.trace['grip_n']) or cell.trace['fork_n'][-1]:
        raise ValueError('Not a free resting tool')
    return cell


def view(cell: BareCell) -> np.ndarray:
    model = cell.model
    d = mj.MjData(model)
    d.qpos[:] = cell.data.qpos
    mj.mj_forward(model,d)
    model.vis.global_.offwidth,model.vis.global_.offheight = 900,500
    camera = mj.MjvCamera()
    camera.azimuth,camera.elevation,camera.distance = 315,-9,.212
    camera.lookat[:] = [*cell.domain.pose[:2],1.059]+np.array([-.05,-.05,0.])
    with mj.Renderer(model,height=500,width=900) as renderer:
        renderer.update_scene(d,camera=camera)
        return renderer.render()


def mesh(model: mj.MjModel, name: str) -> trimesh.Trimesh:
    g = model.geom(name)
    vertices,faces = mesh_arrays(model,g.id)
    vertices = Rotation.from_quat(g.quat[[1,2,3,0]]).apply(vertices)+g.pos
    return trimesh.Trimesh(vertices,faces,process=False)


def export(model: mj.MjModel,dest: Path) -> None:
    scene = trimesh.Scene()
    for name in ('holder','basket_wall','screen','stem','handle'):
        shape = mesh(model,name)
        shape.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[1.,0.,0.]))
        cast(trimesh.visual.ColorVisuals, shape.visual).face_colors = np.rint(model.geom(name).rgba*255).astype(np.uint8)
        scene.add_geometry(shape,node_name=name,geom_name=name)

    def credit(tree: JsonObject) -> None:
        tree['asset']['copyright'] = (
            'Based on La Marzocco Home GS3 Espresso Machine by mvmvsvn, '
            'https://sketchfab.com/3d-models/59efee4d73ee415198eba03e0704d3f8 '
            '(levelled grip, adapted neck, new holder, bottomless filter and screen). '
            'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/')
    with dest.open('xb') as f:
        f.write(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=cast(Callable[[dict[str, object]], None], credit)))


def contacts(cell: BareCell) -> JsonObject:
    import fcl  # ty: ignore[import-not-found]
    import igl  # ty: ignore[import-not-found]
    m = cell.model
    d = mj.MjData(m)
    d.qpos[:] = cell.data.qpos
    mj.mj_forward(m,d)
    mat = m.geom('mat')
    box = trimesh.creation.box(extents=mat.size*2).apply_translation(mat.pos)
    def obj(shape: trimesh.Trimesh) -> JsonObject:
        bvh = fcl.BVHModel()
        bvh.beginModel(len(shape.faces),len(shape.vertices))
        bvh.addSubModel(np.asarray(shape.vertices),np.asarray(shape.faces))
        bvh.endModel()
        return fcl.CollisionObject(bvh)
    floor = obj(box)
    result = {}
    for name in ('basket_wall','screen','handle'):
        v,faces = mesh_arrays(m,m.geom(name).id)
        geom = d.geom(name)
        points = v @ geom.xmat.reshape(3,3).T+geom.xpos
        tool = obj(trimesh.Trimesh(points,faces,process=False))
        distance = fcl.distance(tool,floor,fcl.DistanceRequest(),fcl.DistanceResult())
        signed = igl.signed_distance(points,np.asarray(box.vertices),np.asarray(box.faces),
                                     igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        if not np.isfinite(distance) or not np.isfinite(signed).all():
            raise ValueError('Invalid visible distances')
        result[name] = dict(gap_mm=max(0.,1000.*distance),overlap_mm=max(0.,-1000.*float(signed.min())))
    if any(v['gap_mm']>.25 or v['overlap_mm']>.5 for v in result.values()):
        raise ValueError(result)
    return result


def pickup_movie(folder: Path) -> None:
    """External replay of the actual empty-tool attempt, including any refusal."""
    from coforobo.audit.video import encode
    meta = load(folder/'initial.json')
    report = load(folder/'result.json')
    if meta['scope']!='heel-free-transfer' or report['dose']!=0.:
        raise ValueError('This camera is for the empty-tool pickup only')
    output = folder.parent/(folder.name+'_pickup.mp4')
    if output.exists() or output.with_suffix('.partial.mp4').exists():
        raise FileExistsError(output)
    model,_ = BareStation.from_record(meta['domain']).build()
    model.vis.global_.offwidth,model.vis.global_.offheight = 1280,720
    d = mj.MjData(model)
    with np.load(folder/'world.npz') as data:
        states = data['qpos']
    if len(states)!=report['samples']:
        raise ValueError('Missing physical states')
    cam = mj.MjvCamera()
    cam.azimuth,cam.elevation,cam.distance = 175,-28,.37
    with mj.Renderer(model,height=720,width=1280) as renderer:
        def frames() -> Iterable[Image.Image]:
            for q in states[::40]:
                d.qpos[:] = q
                mj.mj_forward(model,d)
                cam.lookat[:] = d.body('basket').xpos+[-.05,-.05,.025]
                renderer.update_scene(d,camera=cam)
                yield Image.fromarray(renderer.render())
        encode(output,frames())


def audit(dest: Path,check: bool=False) -> JsonObject:
    if not check:
        dest.mkdir(exist_ok=False,parents=True)
    rows = []
    for seed in range(17823002,17823006):
        domain = BareStation.draw(seed)
        m,b = domain.build()
        cell = start(m,b,domain,BareCell)
        t = cell.trace
        base,wood = [np.asarray(t[k])[-100:] for k in ('base_n','handle_mat_n')]
        q = cell.data.qpos
        tilt = Rotation.from_quat(q[[57,58,59,56]]).as_matrix()[2,2]
        if min(base.min(),wood.min())<=0. or abs((base+wood).mean()-cell.mass0*9.81)>.01:
            raise ValueError('Inconsistent free-tool loads')
        row = dict(seed=seed,tilt_deg=float(np.degrees(np.arccos(tilt))),base_N=float(base.mean()),
                   handle_N=float(wood.mean()),mass_kg=cell.mass0,visible=contacts(cell))
        rows.append(row)
        print(row,flush=True)
        if not check and len(rows)==1:
            export(m,dest/'bottomless.glb')
            old = Station.draw(seed)
            before = view(start(*old.build(), old, cast(Callable[..., BareCell], HeldCell)))
            after = view(cell)
            with (dest/'comparison.jpg').open('xb') as f:
                Image.fromarray(np.hstack((before,after))).save(f,format='JPEG',quality=95)
    report = dict(tool=VERSION,scope='passive native reset, 500 ms, final mesh sample',records=rows)
    if check:
        if load(dest/'rest.json')!=report:
            raise ValueError('Different reset audit')
    else:
        save(dest/'rest.json',report)
    return report
