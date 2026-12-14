"""Independent physical replay from actuator targets, with optional offline continuation checkpoint."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldCell
from experiments.stable.late_score import grinding, score
from experiments.common.press_cell import Station
from experiments.tamping.press_data import STATE


def checkpoint(c,folder,n):
    if c.support_n or not c.returned or c.dose!=1. or c.powder.depth.any():
        raise ValueError('Not a clean, loaded pre-press branch')
    state = np.empty(mj.mj_stateSize(c.model,STATE))
    mj.mj_getState(c.model,c.data,state,STATE)
    b = c.powder
    with (folder/'branch.npz').open('xb') as f:
        np.savez_compressed(f,state=state,seed=c.domain.seed,h=b.h,lost=b.lost,vel=b.vel,previous=b.last,
                            tick=n,last=c.prev,free_left=c.free_left,parked=c.parked,stable=c.stable,
                            return_tick=c.return_tick,**{k:getattr(c.bus,k) for k in ('last_tau','last_acc','last_touch')})
    c.controller.history = c.controller.history[-600:]
    c.controller.save(folder/'recent.npz')


def replay(folder,save_branch=False,*,plant=None,wrist=None,hand=None):
    info = json.loads((folder/'initial.json').read_text())
    stats = json.loads((folder/'prefix.json').read_text())
    if stats['failure'] or 'intervention' in info:
        raise ValueError('Expected an uninterrupted ordinary development run')
    cfg = Station.from_record(info['domain'])
    if plant is None:
        m,bed = cfg.build()
        initial = park(m)
        initial[m.joint('head_pitch_joint').qposadr.item()] = .82
        c = HeldCell(cfg,m,bed,initial)
    else:
        if save_branch or plant.trace['ctrl'] or plant.domain.seed!=cfg.seed:
            raise ValueError('Expected a pristine replay cell')
        c,m,bed = plant,plant.model,plant.powder
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    n = len(w['ctrl'])
    if n!=stats['samples'] or n!=len(w['desired']) or c.support_n:
        raise ValueError('Incomplete controls or teacher servo active')
    if bool(wrist)!=('wrist' in info) or wrist and digest(wrist)!=info['wrist']:
        raise ValueError('Missing or changed wrist policy')
    if info.get('hand')!=(digest(hand) if hand else None):
        raise ValueError('Different right controller')
    if wrist:
        from experiments.grip.loaded_servo import install
        nominal = install(c,wrist,hand=hand)
    q = np.zeros(m.nq)
    for i,goal in enumerate(w['nominal'] if wrist else w['desired']):
        q[c.pos] = goal
        error = c.step(q)
        if error:
            raise ValueError((i,error))
    trace = {k:np.asarray(v) for k,v in c.trace.items()}
    trace.update(end_qpos=c.data.qpos,end_qvel=c.data.qvel)
    if 'fields' in w:
        trace.update(fields=np.asarray(c.fields),spill=bed.lost)
    full = info['scope']=='full-development'
    if full:
        from experiments.common.stable_score import surfaces,cycle
        trace.update(surfaces(bed))
    if wrist:
        trace['nominal'] = np.asarray(nominal)
        np.testing.assert_array_equal(w['desired'],[h[6] for h in c.controller.history])
    if hand:
        from experiments.common.proprio import Packet
        with np.load(folder/'packets.npz') as data:
            for k in Packet.__annotations__:
                np.testing.assert_array_equal(data[k],[getattr(h[0],k) for h in c.controller.history])
    if set(trace)!=set(w)-{'desired'}:
        raise ValueError('Signal set mismatch')
    errors = {}
    for k,target in trace.items():
        value = np.asarray(target,float)
        if value.shape!=w[k].shape or not np.isfinite(value).all() or not np.isfinite(w[k]).all():
            raise ValueError(k)
        errors[k] = float(abs(w[k].astype(float)-value).max())
    if max(errors.values())>1e-8:
        raise ValueError(errors)
    anchor = None
    if 'return_tick' in stats:
        anchor = c.return_tick
        if full:
            result,lift = cycle(trace,cfg,None,anchor,bed.bulk)
            if result!=json.loads((folder/'result.json').read_text()):
                raise ValueError('Cycle result mismatch')
        else:
            lift = score(trace,cfg,None,anchor)
        if anchor!=stats['return_tick'] or lift!=json.loads((folder/'lift.json').read_text()):
            raise ValueError('Lift result mismatch')
    verdict = grinding(trace,cfg,None,anchor)
    if verdict!=json.loads((folder/'grinding.json').read_text()):
        raise ValueError('Grinding result mismatch')
    if save_branch:
        checkpoint(c,folder,n)
    return dict(steps=n,max_errors=errors,world=digest(folder/'world.npz'),mujoco=mj.__version__,
                grinding=verdict['task_success'],checkpoint=save_branch)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--save-branch',action='store_true')
    p.add_argument('--wrist',type=Path)
    p.add_argument('--hand',type=Path)
    args = p.parse_args()
    result = replay(**vars(args))
    save(args.folder/'physics.json',result)
    print(result,flush=True)
