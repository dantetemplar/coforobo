"""Physical validation of learned pad feedback on recorded development roll-ins.

Only two finger commands are recomputed. The rest of the commands come from
that roll-in even past the branch, so this is not a full policy evaluation.
No scheduled activation: reject if the network would already have affected
any earlier action. Run the entire feedback network on every prior packet.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_feedback import AXES,PadFeedback
from experiments.common.physical_readout import clone
from experiments.common.proximal_gap import LINK,distances,runs
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load
from experiments.tamping.ungrip_search import START,LONG_END,KEYS,warm,simulate

INPUT = ('q','tau','touch')


def prime(path,nominal,packets):
    feedback = PadFeedback(path)
    for i,base in enumerate(nominal[1:START]):
        previous = SimpleNamespace(**{k:packets[k][i] for k in INPUT})
        delta = feedback.step(base,previous)
        if np.any(delta!=0.):
            raise ValueError(f'Prefix changed at {i+1} ms')
    return feedback,SimpleNamespace(**{k:packets[k][START-1] for k in INPUT})


def live(start,world,packets,path):
    cell = clone(start)
    m = cell.model
    feedback,previous = prime(path,world['nominal'],packets)
    link,tool = m.body(LINK).id,m.body('tamper').id
    lo,hi = m.actuator_ctrlrange.T
    target = np.zeros(m.nq)
    force = np.empty(6)
    load_n,commands = [],[]
    error = None
    for base,actual in zip(world['nominal'][START:LONG_END],world['desired'][START:LONG_END],strict=True):
        delta = feedback.step(base,previous)
        desired = actual.copy()
        desired[AXES] += delta
        if not np.isfinite(desired).all() or (desired<lo-1e-7).any() or (desired>hi+1e-7).any():
            error = 'Invalid target'
            break
        target[cell.pos] = desired
        try:
            error = cell.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            error = str(exc)
        if error:
            break
        previous = cell.controller.history[-1][0]
        normal = 0.
        for j,c in enumerate(cell.data.contact):
            if set(m.geom_bodyid[c.geom])=={link,tool}:
                mj.mj_contactForce(m,cell.data,j,force)
                normal += force[0]
        load_n.append(normal)
        commands.append(desired)
    n = len(commands)
    row = dict(samples=n,failure=error)
    trace = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    if n:
        normal = np.array(load_n)
        np.testing.assert_array_less(normal,trace['right_n'][:,1]+1.e-7)
        idx = np.flatnonzero(normal>.5)
        gaps = distances(m,trace['qpos'],idx)
        bad = idx[gaps>PROTOCOL['max_loaded_gap_mm']]
        applied = np.asarray(commands)
        changed = np.flatnonzero(np.any(applied!=world['desired'][START:START+n],axis=1))
        common = int(changed[0]) if len(changed) else n
        for k in KEYS:
            np.testing.assert_array_equal(trace[k][:common],world[k][START:START+common])
        grip = trace['right_n'].sum(1)+trace['palm_n']
        row.update(loaded=len(idx),violations=len(bad),intervals=runs(bad+START),
                   gap_mm=float(gaps.max(initial=0.)),peak_N=float(normal.max()),
                   first_change_ms=START+common if len(changed) else None,
                   min_grip_N=float(trace['grip_n'].min()),peak_right_N=float(grip.max()),
                   min_park_last100_N=float(trace['park_n'][-100:].min()),
                   remaining_right_N=float(grip[-100:].max()),
                   shift_from_control_mm=float(1000*np.linalg.norm(trace['qpos'][-1,60:63]-world['qpos'][START+n-1,60:63])))
        trace.update(normal=normal,idx=idx,gaps=gaps,desired=applied)
        for k in INPUT:
            trace[k] = np.asarray([getattr(v[0],k) for v in cell.controller.history[:n]])
    return row,trace


def run(folder,dest,models):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=False,parents=True)
    seed = load(folder/'initial.json')['domain']['seed']
    specs = {p.name:p/'pad.pt' for p in models}
    if len(specs)!=len(models) or set(specs)&{'control','repeat'}:
        raise ValueError('Need distinct learned models')
    for model in models:
        if seed in load(model/'fit.json')['seeds']:
            raise ValueError('Pad training and validation overlap')
    save(dest/'source.json',dict(autonomous=False,scope='held-out release only, recorded other drives',
                                 folder=str(folder),world=digest(folder/'world.npz'),seed=seed,
                                 packets=digest(folder/'packets.npz'),start=START,end=LONG_END,
                                 models={k:digest(f) for k,f in specs.items()}))
    with np.load(folder/'world.npz') as data,np.load(folder/'packets.npz') as signals:
        world = {k:data[k][:LONG_END] for k in (*KEYS,'nominal','desired')}
        packets = {k:signals[k][:START] for k in INPUT}
    if len(world['desired'])!=LONG_END:
        raise ValueError('Truncated reference')
    np.testing.assert_array_equal(world['desired'][:,AXES],world['nominal'][:,AXES])
    c = warm(folder,world)
    print(folder,'exact prefix',START,flush=True)
    results = {}
    for name in ('control',*specs,'repeat'):
        if name in specs:
            row,trace = live(c,world,packets,specs[name])
        else:
            row,trace = simulate(c,world,{},LONG_END)
        with (dest/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
        results[name] = row
        print(name,row,flush=True)
    if results['control']!=results['repeat']:
        raise ValueError('Control divergence')
    save(dest/'results.json',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('models',type=Path,nargs='+')
    run(**vars(p.parse_args()))
