"""Training-only physical probes around a loaded tamper release.

Replay the learner's actual desired stream through the unchanged cell, then
branch into smooth motor perturbations. No world observation goes to the
motor servo. The diagnostic perturbations are NOT deployed, and neither the
control nor any variant constitutes a fresh autonomous success.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldCell
from experiments.common.physical_readout import clone
from experiments.common.press_cell import Station
from experiments.common.proximal_gap import LINK,distances,runs
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load

START = 56500
END = 57300
KEYS = ('qpos','qvel','ctrl','grip_n','right_n','palm_n','park_n','depth','heel_n','base_n')
# Offline sensitivity basis, in actuator order. Positive middle flexion
# holds that proximal pad longer, negative opens it earlier.
PROBES = {'control':{},'earlier':{41:-.012},'later':{41:.012},
          'lead_pair':{41:-.012,43:-.012},'lag_pair':{41:.012,43:.012},
          'lead_thumb':{39:.012},'lag_thumb':{39:-.012},
          'differential':{41:-.012,43:.012},'opposite':{41:.012,43:-.012},
          'curl':{42:.025},'extend':{42:-.025},'repeat':{}}


LONG_END = 58000
WIDE = {'control':{},'earlier':{41:-.012},'opposite':{41:.012,43:-.012},
        'lead18':{41:-.018},'lead24':{41:-.024},'lead32':{41:-.032},
        'cross18':{41:-.018,43:.006},'cross24':{41:-.024,43:.006},
        'split':{41:.006,43:-.018},'index':{43:-.018},'repeat':{}}


def perturb(values,end=END):
    pulse = np.zeros((end-START,45))
    for i,angle in values.items():
        if i not in (39,41,42,43) or abs(angle)>.04:
            raise ValueError('Invalid exploration')
        pulse[100:501,i] = angle*np.sin(np.linspace(0.,np.pi,401))**2
    return pulse


def warm(folder,world):
    meta = load(folder/'initial.json')
    cfg = Station.from_record(meta['domain'])
    if (cfg.seed>=10**9 or meta['scope']!='full-development' or 'intervention' in meta
            or not load(folder/'result.json')['success'] or len(world['desired'])<END):
        raise ValueError('Need a full ordinary training roll-in')
    m,bed = cfg.build()
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = HeldCell(cfg,m,bed,initial)
    goal = np.zeros(m.nq)
    if c.support_n:
        raise ValueError('Unexpected teacher')
    for i,base in enumerate(world['desired'][:START]):
        goal[c.pos] = base
        if error:=c.step(goal):
            raise ValueError((i,error))
    np.testing.assert_array_equal(c.data.qpos,world['qpos'][START])
    for k in KEYS:
        np.testing.assert_array_equal(c.trace[k],world[k][:START])
    # Trim logs only. START is a multiple of all integration/storage strides.
    for values in c.trace.values():
        values.clear()
    c.controller.history.clear()
    c.fields.clear()
    return c


def simulate(start,world,values,end=END):
    c = clone(start)
    m = c.model
    link = m.body(LINK).id
    tamper = m.body('tamper').id
    lo,hi = m.actuator_ctrlrange.T
    target = np.zeros(m.nq)
    force = np.empty(6)
    load_n = []
    failure = None
    goals = world['desired'][START:end]+perturb(values,end)
    for base in goals:
        if not np.isfinite(base).all() or (base<lo-1e-7).any() or (base>hi+1e-7).any():
            failure = 'Invalid target'
            break
        target[c.pos] = base
        try:
            failure = c.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            failure = str(exc)
        if failure:
            break
        normal = 0.
        for j,contact in enumerate(c.data.contact):
            a,b = m.geom_bodyid[contact.geom]
            if (a==link and b==tamper) or (a==tamper and b==link):
                mj.mj_contactForce(m,c.data,j,force)
                normal += force[0]
        load_n.append(normal)
    n = len(load_n)
    trace = {k:np.asarray(c.trace[k][:n]) for k in KEYS}
    if not values:
        if failure or n!=end-START:
            raise ValueError(('Control failure',failure))
        for k in KEYS:
            np.testing.assert_array_equal(trace[k],world[k][START:end])
    row = dict(samples=n,failure=failure)
    if n:
        normal = np.array(load_n)
        np.testing.assert_array_less(normal,trace['right_n'][:,1]+1.e-7)
        idx = np.flatnonzero(normal>.5)
        gaps = distances(m,trace['qpos'],idx)
        bad = idx[gaps>PROTOCOL['max_loaded_gap_mm']]
        row.update(loaded=len(idx),violations=len(bad),intervals=runs(bad+START),
                   gap_mm=float(gaps.max(initial=0.)),peak_N=float(normal.max()),
                   min_grip_N=float(trace['grip_n'].min()),
                   min_park_last100_N=float(trace['park_n'][-100:].min()),
                   remaining_right_N=float((trace['right_n'].sum(1)+trace['palm_n'])[-100:].max()),
                   shift_from_control_mm=float(1000*np.linalg.norm(trace['qpos'][-1,60:63]-world['qpos'][START+n-1,60:63])))
        trace.update(normal=normal,idx=idx,gaps=gaps,desired=goals[:n])
    return row,trace


def run(folder,dest,wide=False):
    end,probes = (LONG_END,WIDE) if wide else (END,PROBES)
    dest.mkdir(exist_ok=False,parents=True)
    source = dict(autonomous=False,scope='offline release perturbations on recorded desired',
                  folder=str(folder),world=digest(folder/'world.npz'),start=START,end=end,
                  exact=list(KEYS),probes=probes)
    save(dest/'source.json',source)
    with np.load(folder/'world.npz') as data:
        world = {k:data[k][:end] for k in (*KEYS,'desired')}
    c = warm(folder,world)
    print(folder,'exact prefix',START,flush=True)
    results = {}
    for name,values in probes.items():
        row,trace = simulate(c,world,values,end)
        print(name,row,flush=True)
        with (dest/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
        results[name] = row
    if results['repeat']!=results['control']:
        raise ValueError('Nonrepeatable control')
    save(dest/'results.json',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--wide',action='store_true')
    run(**vars(p.parse_args()))
