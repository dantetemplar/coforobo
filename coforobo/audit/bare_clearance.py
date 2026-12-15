"""Independent visual station and two-hand checks on the heel-free geometry."""


from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.audit.cell_clearance import inspect_states
from coforobo.audit.check_shell import mesh_arrays
from coforobo.audit.held_audit import clearance
from coforobo.env.bare import BareStation, check_model
from coforobo.types import JsonObject
from coforobo.util import digest, load


def palm_pad(m: mj.MjModel,states: np.ndarray) -> JsonObject:
    """Check every integration sample of the specific pair that blocked the button."""
    import fcl  # ty: ignore[import-not-found]
    d = mj.MjData(m)
    meshes = []
    for key in ('left_hand_mount','right_hand_index_1_link'):
        body = m.body(key).id
        g, = np.flatnonzero((m.geom_bodyid==body)&(m.geom_group==2))
        vertices,faces = mesh_arrays(m,int(g))
        bvh = fcl.BVHModel()
        bvh.beginModel(len(vertices),len(faces))
        bvh.addSubModel(vertices,faces)
        bvh.endModel()
        meshes.append((int(g),bvh))
    closest = np.inf
    when = None
    narrow = hits = 0
    for i,q in enumerate(states):
        d.qpos[:] = q
        mj.mj_kinematics(m,d)
        # Place both visible meshes using body FK, not the collision hulls.
        positions = []
        for g,_ in meshes:
            body = m.geom_bodyid[g]
            positions.append(d.xpos[body]+d.xmat[body].reshape(3,3) @ m.geom_pos[g])
        gap = np.linalg.norm(positions[1]-positions[0])-sum(m.geom_rbound[g] for g,_ in meshes)
        if gap>min(.03,closest):
            continue
        narrow += 1
        mj.mj_fwdPosition(m,d)
        objects = []
        for (g,bvh),position in zip(meshes,positions,strict=True):
            if np.linalg.norm(position-d.geom_xpos[g])>1.e-10:
                raise ValueError('Different mesh placement')
            objects.append(fcl.CollisionObject(bvh,fcl.Transform(d.geom_xmat[g].reshape(3,3),position)))
        distance = fcl.distance(*objects,fcl.DistanceRequest(),fcl.DistanceResult())
        if not np.isfinite(distance):
            raise ValueError('Invalid triangle distance')
        if distance<=0.:
            hits += 1
        if distance<closest:
            closest,when = distance,i
    return dict(samples=len(states),narrow=narrow,hits=hits,at_ms=when,
                min_mm=float(max(0.,closest)*1000.) if closest<=.03 else None)


def inspect(folder: Path) -> JsonObject:
    info = load(folder/'initial.json')
    if info['scope'] not in ('heel-free-prefix','heel-free-turn','heel-free-turn-ppo','bare-kinematic-training') or 'intervention' in info:
        raise ValueError('Expected bare development trace')
    cfg = BareStation.from_record(info['domain'])
    if cfg.seed>=10**9 or cfg.pulse:
        raise ValueError('Reserved or disturbed scene')
    m,_ = cfg.build()
    check_model(m)
    with np.load(folder/'world.npz') as data:
        states = np.vstack((data['qpos'],data['end_qpos']))
    station = inspect_states(m,states)
    pair = palm_pad(m,states)
    hands = clearance(m,states,0) if not pair['hits'] else None
    result = dict(scope=info['scope'],world=digest(folder/'world.npz'),seed=cfg.seed,
                  station=station,hands=hands,palm_pad=pair)
    print(folder.name,station['intersections'],hands,pair,flush=True)
    return result
