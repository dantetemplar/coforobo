"""Independent checks of saved no-heel prefixes; no controller receives world state."""


from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.audit.bare_prefix import evaluate
from coforobo.audit.check_shell import mesh_arrays
from coforobo.audit.protocol import PROTOCOL
from coforobo.control.proprio import Packet
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.env.bed import Bed
from coforobo.physics import SplitStep
from coforobo.policy.pickup_bc import park
from coforobo.types import JsonObject, Trace
from coforobo.util import digest, load


def actor(folder: Path, cfg: BareStation, m: mj.MjModel, model: Path, visual: Path,
          recorded: np.ndarray, failure: str | None, gpu: bool, *, residual: Path | None = None,
          blocks: list[np.ndarray] | None = None) -> None:
    raise RuntimeError('Legacy fixed-window actor audit removed; use the v3 policy audit')


class VisualGrip:
    def __init__(self, cell: BareCell) -> None:
        import fcl  # ty: ignore[import-not-found]
        m = cell.model
        self.wood = m.geom('handle').id
        self.links = {}
        self.meshes = {}
        for body,i in cell.digits.items():
            visual, = np.flatnonzero((m.geom_bodyid==body)&(m.geom_group==2))
            self.links[i] = (int(visual),m.body(body).name)
        for g in [self.wood,*(v[0] for v in self.links.values())]:
            v,f = mesh_arrays(m,g)
            b = fcl.BVHModel()
            b.beginModel(len(v),len(f))
            b.addSubModel(v,f)
            b.endModel()
            self.meshes[g] = (b,v,f)
        self.rows = []

    def sample(self, cell: BareCell, t: int) -> None:
        import fcl  # ty: ignore[import-not-found]
        import igl  # ty: ignore[import-not-found]
        d = cell.data
        w = self.wood
        def obj(g: int) -> JsonObject:
            return fcl.CollisionObject(self.meshes[g][0],fcl.Transform(d.geom_xmat[g].reshape(3,3),d.geom_xpos[g]))
        for i,force in enumerate(cell.trace['grip_n'][-1]):
            if force<=.5:
                continue
            g,name = self.links[i]
            distance = fcl.distance(obj(g),obj(w),fcl.DistanceRequest(),fcl.DistanceResult())
            points = self.meshes[g][1] @ d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]-d.geom_xpos[w]
            local = points @ d.geom_xmat[w].reshape(3,3)
            _,v,f = self.meshes[w]
            signed = igl.signed_distance(local,v,f,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
            if not np.isfinite(distance) or not np.isfinite(signed).all():
                raise ValueError('Invalid visible mesh distance')
            self.rows.append(dict(ms=t,link=name,normal_N=float(force),gap_mm=max(0.,1000.*distance),
                                  inside_mm=max(0.,-float(signed.min())*1000)))


def physics(folder: Path, cfg: BareStation, m: mj.MjModel, bed: Bed, w: Trace,
            failure: str | None, anchor: int | None, issued: np.ndarray, *,
            corrected: bool = False) -> JsonObject:
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg,m,bed,initial)
    grip = VisualGrip(c)
    cmd = initial.copy()
    count = len(w['nominal'])
    for i,goal in enumerate(issued[:count] if corrected else w['nominal']):
        cmd[c.pos] = goal
        error = c.step(cmd)
        if error and (i+1!=count or failure!=error):
            raise ValueError((i,error))
        if i%100==0 or i==count-1:
            grip.sample(c,i)
    refused = len(issued)-count
    if refused:
        # A whitelist refusal can happen after mj_step2 and the command log,
        # but before the corresponding physical trace row. Verify it too.
        cmd[c.pos] = issued[-1]
        try:
            c.step(cmd)
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            if str(exc)!=failure:
                raise
        else:
            raise ValueError('Missing terminal refusal')
    for key,v in c.trace.items():
        np.testing.assert_array_equal(v[:count],w[key])
    for key,v in dict(end_qpos=c.data.qpos,end_qvel=c.data.qvel,fields=c.fields,spill=c.powder.lost,
                      final_surface=c.powder.surface(), **c.powder.particle_log()).items():
        np.testing.assert_array_equal(v,w[key])
    if c.return_tick!=anchor:
        raise ValueError('Different loaded return')
    with np.load(folder/'packets.npz') as p:
        for k in Packet.__annotations__:
            np.testing.assert_array_equal(p[k],[getattr(h[0],k) for h in c.controller.history])
        np.testing.assert_array_equal(issued,[h[6] for h in c.controller.history])
    bad = [row for row in grip.rows if row['gap_mm']>PROTOCOL['max_loaded_gap_mm'] or
           row['inside_mm']>PROTOCOL['max_loaded_overlap_mm']]
    extra = dict(refused_step=True) if refused else {}
    return dict(exact_steps=count,channels=len(c.trace),period_ms=100,contacts=grip.rows,violations=bad,**extra,
                packets=digest(folder/'packets.npz'))


def check(root: Path,series: str,index: int,mode: str) -> JsonObject:
    plan = load(root/(series+'_plan.json'))
    folder = root/(series+str(index))
    info = load(folder/'initial.json')
    if mode=='physics':
        expected = info.get('physics')
        selected = SplitStep()
        if expected is None and selected.name!='native':
            raise ValueError('Historical reference: set COFOROBO_SIM=native for exact physics audit')
        if expected is not None and expected!=selected.provenance():
            raise ValueError(f'Exact physics audit requires the recorded runtime: {expected}')
    report = load(folder/'result.json')
    seed = plan['seeds'][index]
    cfg = BareStation.draw(seed)
    if 'coffee' not in info['domain']:
        cfg = replace(cfg, coffee='columns')
    domain = {'coffee': 'columns', **info['domain']}
    turn = bool(plan.get('turn',False))
    if (info['scope']!=('heel-free-turn' if turn else 'heel-free-prefix') or
            info['tool']!=VERSION or plan['tool']!=VERSION or
            domain!=json.loads(json.dumps(asdict(cfg))) or not plan['no_retries'] or
            seed>=10**9 or len(set(plan['seeds']))!=len(plan['seeds']) or
            plan.get('camera')!=info.get('camera')):
        raise ValueError('Different domain or scope')
    m,bed = cfg.build()
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    if turn:
        from coforobo.teacher.bare_turn import evaluate as evaluate_turn
        actual = evaluate_turn(w,cfg,report['failure'],report['return_tick'])
    else:
        actual = evaluate(w,cfg,report['failure'],report['return_tick'])
    if any(v!=report[k] for k,v in actual.items()):
        raise ValueError('Different physical diagnosis')
    with np.load(folder/'packets.npz') as data:
        issued = data['desired']
    count = len(w['nominal'])
    if len(issued) not in (count,count+1) or (len(issued)>count and not report['failure']):
        raise ValueError('Mismatch in command count')
    np.testing.assert_array_equal(issued[:count],w['nominal'])
    if mode=='actor':
        test = actor(folder,cfg,m,root/plan['actor']/'actor.pt',root/plan['visual']/'visual.npz',
                     issued,report['failure'],True)
    else:
        test = physics(folder,cfg,m,bed,w,report['failure'],report['return_tick'],issued)
    if not isinstance(test, dict):
        raise TypeError('Audit step returned no result')
    if turn:
        test['landed'] = actual['landed']
    return dict(name=folder.name,mode=mode,seed=seed,world=digest(folder/'world.npz'),
                scope='prefix only',level_lift=actual['level_lift'],through_return=actual['through_return'],**test)
