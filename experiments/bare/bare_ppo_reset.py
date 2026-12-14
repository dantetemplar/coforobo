"""Exact native RL reset collection from unassisted field5 development roll-ins.

Each reset is immediately before one 300 ms field query. The frozen policy
computes its forecast from the saved sensor history, not future controls.
World state is for resetting the plant, never an input to either actor.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.bare import BareCell,BareStation
from experiments.common.carry_data import filters
from experiments.common.cell_teacher import save
from experiments.common.proprio import Packet
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load

STATE = mj.mjtState.mjSTATE_INTEGRATION
QUERIES = (117,120,153,351,354)
KEYS = ('qpos','qvel','ctrl','grip_n','fork_n','fork_pads_n','base_n','handle_mat_n','pad_n','travel','dose')


def start(cfg):
    m,bed = cfg.build()
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    return BareCell(cfg,m,bed,initial)


def snapshot(cell,policy,tick,obs):
    m,bed = cell.model,cell.powder
    if policy.buffer or not cell.picked or cell.domain.pulse or bed.bound or cell.dose not in (0.,1.):
        raise ValueError('Not a clean training boundary')
    state = np.empty(mj.mj_stateSize(m,STATE))
    mj.mj_getState(m,cell.data,state,STATE)
    # Save the exact history of the frozen network, not a rollout trajectory.
    data = dict(state=state,tick=tick,prev=cell.prev,history=np.stack(policy.history),estimate=policy.estimate,
                confidence_mass=policy.mass,increment=policy.increment,**obs,**filters(cell))
    for key in ('picked','returned','stable','pressed_steps','fill_steps','dose'):
        data[key] = getattr(cell,key)
    data.update(return_tick=cell.return_tick or 0,h=bed.h,lost=bed.lost,vel=bed.vel,bed_last=bed.last,
                fill=bed.fill,flow=bed.flow)
    for key in ('last_tau','last_acc','last_touch'):
        data[key] = getattr(cell.bus,key)
    for key in Packet.__annotations__:
        data['recent_'+key] = np.stack([getattr(h[0],key) for h in cell.controller.history[-100:]])
    return {k:np.array(v,copy=True) for k,v in data.items()}


def restore(cell,data):
    """Restore only at an RL episode boundary, including the solver warm start."""
    m,b = cell.model,cell.powder
    mj.mj_setState(m,cell.data,data['state'],STATE)
    cell.prev = data['prev'].copy()
    for key in ('picked','returned','stable','pressed_steps','fill_steps','dose'):
        setattr(cell,key,data[key].item())
    cell.return_tick = int(data['return_tick']) or None
    b.h,b.vel,b.last = [data[k].copy() for k in ('h','vel','bed_last')]
    b.fill,b.lost,b.flow = [float(data[k]) for k in ('fill','lost','flow')]
    if b.fill:
        b.update_heights()
    else:
        from experiments.common.bed import FLOOR
        b.initial.fill(FLOOR)
        b.mass.fill(0.)
    cell.payload()
    for key in ('last_tau','last_acc','last_touch'):
        setattr(cell.bus,key,data[key].copy())
    ctr = cell.controller
    for key in ('prev_v','prev_xyz','residual'):
        setattr(ctr.state,key,data[key].copy())
    f = ctr.fusion
    f.slow,f.rest,f.filtered = float(data['slow']),float(data['rest']),data['filtered'].copy()
    f.memory.fast,f.memory.slow = data['fast'].copy(),data['memory'].copy()
    f.packet = None
    f.samples.clear()
    f.trace.clear()
    f.requests.clear()
    ctr.servo.relief = float(data['relief'])
    ctr.history.clear()
    cell.fields.clear()
    cell.trace.clear()
    # Cell.step uses len(ctrl) for the bed's 10 ms and logging's 100 ms
    # cadence. Preserve its original alignment; no counter enters a policy.
    cell.trace['ctrl'].extend([None]*(int(data['tick'])%100))


def frozen_query(policy,data):
    policy.history.clear()
    policy.history.extend(data['history'])
    policy.buffer.clear()
    policy.diagnostics.clear()
    policy.estimate = data['estimate'].copy()
    policy.mass = float(data['confidence_mass'])
    policy.increment = data['increment'].copy()
    first = policy.act({k:data[k] for k in ('rgb','sensors','previous')})
    # Actor.act only uses its cached curve for the following two emissions.
    # Inactive joints carry the last issued float32 goal into the next call.
    blocks = [first]
    for active in policy.buffer:
        last = blocks[-1][-1].astype('f')
        goals = np.broadcast_to(last,(100,45)).astype(float).copy()
        goals[:,policy.joints] = active
        goals = np.clip(goals,*policy.limits.T)
        if abs(np.diff(goals,axis=0,prepend=last[None])).max()>.004:
            raise ValueError('Angular velocity limit')
        blocks.append(goals)
    forecast = np.vstack(blocks)
    if forecast.shape!=(300,45):
        raise ValueError('Invalid BC horizon')
    return forecast


def collect(root,base,index,dest):
    torch.set_num_threads(1)
    plan = load(root/'plan.json')
    source = base/f'turn{index}' if index<4 else root/f'train{index-4}'
    meta = load(source/'initial.json')
    result = load(source/'result.json')
    seed = plan['train'][index]
    cfg = BareStation.draw(seed)
    model,visual = base/'field5/actor.pt',base/'vision2/visual.npz'
    expected = dict(actor=digest(model),visual=digest(visual))
    if (meta['weights']!=expected or any(v!=plan[k] for k,v in expected.items()) or
            seed in plan['held'] or seed>=10**9 or meta['domain']!=json.loads(json.dumps(asdict(cfg))) or
            meta['scope']!='heel-free-turn' or 'intervention' in meta):
        raise ValueError('Different model, scene or split')
    dest.mkdir(exist_ok=False,parents=True)
    cell = start(cfg)
    policy = Actor(model,visual,cell.model.actuator_ctrlrange,gpu=True)
    with np.load(source/'world.npz') as data:
        world = {k:data[k] for k in (*KEYS,'nominal','end_qpos','end_qvel')}
    with np.load(source/'observations.npz') as data:
        senses = dict(data)
    n = len(world['nominal'])
    if n!=result['samples'] or n!=len(world['ctrl']):
        raise ValueError('Partial roll-in archive')
    q = cell.model.qpos0.copy()
    steps = 0
    rows = []
    for i,t in enumerate(senses['ticks']):
        if t!=100*i+cfg.rgb_lag_ms or i>max(QUERIES) or t>=n:
            break
        if i==0:
            for _ in range(t):
                # Before the first camera delivery Environment.observe() returns
                # the previous command in SDK float32, not internal float64.
                q[cell.pos] = cell.prev.astype('f')
                np.testing.assert_array_equal(q[cell.pos],world['nominal'][_])
                if cell.step(q):
                    raise ValueError('Reset failure')
            steps = int(t)
        if steps!=t:
            raise ValueError('Misaligned sensor delivery')
        np.testing.assert_array_equal(cell.data.qpos,world['qpos'][t])
        np.testing.assert_array_equal(cell.prev.astype('f'),senses['previous'][i])
        image = np.zeros((2,448,544,3),np.uint8)
        image[:,192:336,160:336] = senses['rgb'][i]
        obs = dict(rgb=image,sensors=senses['sensors'][i],previous=senses['previous'][i])
        if i in QUERIES:
            if not cell.picked:
                raise ValueError('Expected independent physical pickup')
            data = snapshot(cell,policy,t,obs)
            with (dest/f'{i}.npz').open('xb') as f:
                np.savez_compressed(f,**data)
            rows.append(dict(query=i,tick=int(t),available=min(300,n-int(t)),sha256=digest(dest/f'{i}.npz')))
            print(index,seed,rows[-1],flush=True)
        block = policy.act(obs)
        stop = min(t+100,n)
        np.testing.assert_array_equal(block[:stop-t],world['nominal'][t:stop])
        for action in block[:stop-t]:
            q[cell.pos] = action
            failure = cell.step(q)
            steps += 1
            if failure and (steps!=n or failure!=result['failure']):
                raise ValueError((steps,failure))
        if steps==n:
            break
    for k in KEYS:
        np.testing.assert_array_equal(cell.trace[k],world[k][:steps])
    if rows:
        with (dest/'reference.npz').open('xb') as f:
            np.savez_compressed(f,**{f'{row["query"]}_{k}':world[k][row['tick']:row['tick']+300]
                                     for row in rows for k in (*KEYS,'nominal')})
    save(dest/'index.json',dict(seed=seed,source=str(source),weights=expected,world=digest(source/'world.npz'),
                                prefix_steps=steps,rows=rows,failure=result['failure']))
    print('exact',steps,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('index',type=int,choices=range(8))
    p.add_argument('dest',type=Path)
    collect(**vars(p.parse_args()))
