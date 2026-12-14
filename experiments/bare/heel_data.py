"""Offline pre-landing checkpoints of real learner states, with exact prefix checks."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldCell
from experiments.common.press_cell import Station
from experiments.tamping.press_data import STATE
from experiments.common.proprio import Packet
from experiments.common.stable_physics import checkpoint


def collect(source,dest,tick):
    info = json.loads((source/'initial.json').read_text())
    cfg = Station.from_record(info['domain'])
    if cfg.seed>=1000000000 or 'intervention' in info or tick%100:
        raise ValueError('Expected development prefix on a camera boundary')
    with np.load(source/'world.npz') as data:
        controls = data['desired']
        expected = {k:data[k][:tick] for k in ('qpos','qvel','ctrl','grip_n','heel_n','base_n','dose')}
    if len(controls)<=tick:
        raise ValueError('Missing physical state')
    dest.mkdir(exist_ok=False,parents=True)
    m,bed = cfg.build()
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = HeldCell(cfg,m,bed,initial)
    goal = np.zeros(m.nq)
    for i,angles in enumerate(controls[:tick]):
        goal[c.pos] = angles
        error = c.step(goal)
        if error:
            raise ValueError((i,error))
    for key, array in expected.items():
        np.testing.assert_array_equal(c.trace[key],array)
    checkpoint(c,dest,tick)
    report = dict(source=str(source),hash=digest(source/'world.npz'),tick=tick,
                  domain=info['domain'],prefix_exact=list(expected))
    save(dest/'source.json',report)
    print(source,tick,'exact',flush=True)


def restore(folder, *, warm=None):
    info = json.loads((folder/'source.json').read_text())
    source = Path(info['source'])
    if digest(source/'world.npz')!=info['hash']:
        raise ValueError('Changed learner recording')
    cfg = Station.from_record(info['domain'])
    with np.load(folder/'branch.npz') as data:
        s = dict(data)
    tick = int(s['tick'])
    if tick!=info['tick'] or tick%100 or int(s['seed'])!=cfg.seed:
        raise ValueError('Different domain or powder update alignment')
    m,b = cfg.build()
    c = HeldCell(cfg,m,b,m.qpos0.copy())
    b.h,b.lost,b.vel,b.last,b.fill = s['h'],float(s['lost']),s['vel'],s['previous'],1.
    b.update_heights()
    c.payload()
    mj.mj_setState(m,c.data,s['state'],STATE)
    c.free_left,c.parked,c.stable = bool(s['free_left']),int(s['parked']),int(s['stable'])
    c.picked,c.returned,c.return_tick = True,True,int(s['return_tick'])
    c.fill_steps,c.dose = 3500,1.
    c.prev = s['last'].copy()
    c.nominal = c.prev.copy()
    for key in ('last_tau','last_acc','last_touch'):
        setattr(c.bus,key,s[key].copy())
    with np.load(warm if warm else folder/'recent.npz') as data:
        recent = {k:data[k][:tick] for k in (*Packet.__annotations__, 'desired', 'speed')}
    if warm:
        with np.load(source/'world.npz') as data:
            np.testing.assert_array_equal(recent['desired'],data['desired'][:tick])
    for i, goal in enumerate(recent['desired']):
        p = Packet(**{k:recent[k][i] for k in Packet.__annotations__})
        c.controller.command(p,goal,recent['speed'][i])
    c.controller.history.clear()
    # Recompute kinematics for the teacher in scratch data, never overwrite a restored solver.
    with np.load(source/'world.npz') as w:
        goals = w['desired'][tick:]
        np.testing.assert_array_equal(c.data.qpos,w['qpos'][tick])
    return c,source,tick,goals


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--tick',type=int,default=34200)
    collect(**vars(p.parse_args()))
