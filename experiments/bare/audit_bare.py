"""Independent checks of saved no-heel prefixes; no controller receives world state."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.bare import BareCell,BareStation,VERSION
from experiments.bare.bare_prefix import evaluate
from experiments.common.cell_teacher import save
from experiments.common.check_shell import mesh_arrays
from experiments.common.proprio import Packet
from experiments.stable.stable_actor import Actor
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


def actor(folder,cfg,m,model,visual,recorded,failure,gpu,*,residual=None,blocks=None):
    info = load(folder/'initial.json')
    expected = dict(actor=digest(model),visual=digest(visual))
    if residual is not None:
        if info['scope']!='heel-free-turn-ppo':
            raise ValueError('Not a residual experiment')
        expected['residual'] = digest(residual)
    if info['weights']!=expected:
        raise ValueError('Different weights')
    camera = info.get('camera')
    if camera:
        from experiments.perception.fisheye_sight import FisheyeActor,VERSION as LENS
        if camera!=LENS:
            raise ValueError('Unknown camera')
        policy = FisheyeActor(model,visual,m.actuator_ctrlrange,gpu=gpu)
    else:
        policy = Actor(model,visual,m.actuator_ctrlrange,gpu=gpu)
    with np.load(folder/'observations.npz') as data:
        rgb,packet,prev,ticks = [data[k] for k in ('rgb','sensors','previous','ticks')]
    np.testing.assert_array_equal(ticks,np.arange(len(ticks))*100+cfg.rgb_lag_ms)
    np.testing.assert_array_equal(recorded[ticks-1].astype('f'),prev)
    maximum = 363 if info['scope'] in ('heel-free-turn','heel-free-turn-ppo') else 282
    if len(ticks)!=load(folder/'result.json')['queries'] or not 1<=len(ticks)<=maximum:
        raise ValueError('Incomplete queries')
    image = np.zeros((2,448,544,3),np.uint8)
    count = 0
    for t,pair,signals,prior in zip(ticks,rgb,packet,prev,strict=True):
        if camera:
            image = pair
        else:
            image[:,192:336,160:336] = pair
        try:
            value = policy.act(dict(rgb=image,sensors=signals,previous=prior))
        except ValueError as exc:
            if str(exc)!=failure or t!=ticks[-1] or t!=len(recorded):
                raise
            break
        if blocks is not None:
            blocks.append(value)
        target = recorded[t:t+100]
        np.testing.assert_array_equal(value[:len(target)],target)
        count += len(target)
    if count!=len(recorded)-cfg.rgb_lag_ms:
        raise ValueError('Missing nominal samples')
    return dict(exact_commands=count,queries=len(ticks),weights=info['weights'],
                observations=digest(folder/'observations.npz'),**({'camera':camera} if camera else {}))


class VisualGrip:
    def __init__(self,cell):
        import fcl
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

    def sample(self,cell,t):
        import fcl
        import igl
        d = cell.data
        w = self.wood
        def obj(g):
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


def physics(folder,cfg,m,bed,w,failure,anchor,issued,*,corrected=False):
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
                      final_surface=c.powder.surface()).items():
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


def check(root,series,index,mode):
    plan = load(root/(series+'_plan.json'))
    folder = root/(series+str(index))
    info = load(folder/'initial.json')
    report = load(folder/'result.json')
    seed = plan['seeds'][index]
    cfg = BareStation.draw(seed)
    turn = bool(plan.get('turn',False))
    if (info['scope']!=('heel-free-turn' if turn else 'heel-free-prefix') or
            info['tool']!=VERSION or plan['tool']!=VERSION or
            info['domain']!=json.loads(json.dumps(asdict(cfg))) or not plan['no_retries'] or
            seed>=10**9 or len(set(plan['seeds']))!=len(plan['seeds']) or
            plan.get('camera')!=info.get('camera')):
        raise ValueError('Different domain or scope')
    m,bed = cfg.build()
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    if turn:
        from experiments.bare.bare_turn import evaluate as evaluate_turn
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
    if turn:
        test['landed'] = actual['landed']
    return dict(name=folder.name,mode=mode,seed=seed,world=digest(folder/'world.npz'),
                scope='prefix only',level_lift=actual['level_lift'],through_return=actual['through_return'],**test)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('series')
    p.add_argument('index',type=int)
    p.add_argument('mode',choices=('actor','physics'))
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = check(args.root,args.series,args.index,args.mode)
    dest = args.root/f'{args.series}{args.index}_{args.mode}.json'
    if args.check:
        if result!=load(dest):
            raise ValueError('Different evidence')
    else:
        save(dest,result)
    print({k:v for k,v in result.items() if k not in ('contacts','violations')},len(result.get('violations',[])))
