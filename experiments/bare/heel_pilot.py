"""Local physical heel feedback probe from exact late states. Not deployed.

Compare wrist7 to the same live wrist plus a motor-history readout trained
on older trials. Other joints receive their original recorded commands.
Branch at 52 s only for analysis, with no nominal extension. Full development
outcomes (including Unstable finish) must never be replaced by this probe.
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.cell_teacher import save
from experiments.bare.heel_observer import read,regression
from experiments.common.held_press import HeldCell
from experiments.common.physical_readout import clone
from experiments.common.press_cell import Station
from experiments.grip.reaction_labels import directions
from experiments.common.stable_review import load
from experiments.common.support_net import Support
from experiments.tamping.ungrip_search import KEYS

START = 52000


def features(packet):
    return np.concatenate([getattr(packet,k)[np.r_[14:22,31:38]] for k in ('q','dq','tau')])


def learned(root):
    info = load(root/'heelobserver1.json')
    records = []
    centers = []
    for name,hashes in info['training'].items():
        folder = root/name
        row = read(folder)
        if row['source']!=hashes or row['seed']>=17743000:
            raise ValueError('Different historical sensor training split')
        with np.load(folder/'world.npz') as data:
            centers.append(data['desired'][START::200])
        records.append(row)
    # Fixed training-only conversion from a bounded compressive displacement
    # to seven angles, never inverse kinematics inside the probe controller.
    from experiments.grip.pair_feedback import Arms
    direction = directions(Arms().model,np.concatenate(centers)).mean(0)
    return regression(records,'motors'),direction


def warm(folder,w,wrist):
    info = load(folder/'initial.json')
    cfg = Station.from_record(info['domain'])
    if (cfg.seed not in (17768001,17768002) or 'intervention' in info or cfg.pulse or
            info['wrist']!=digest(wrist) or len(w['ctrl'])!=60000+cfg.rgb_lag_ms):
        raise ValueError('Expected specified complete-duration development trace')
    model,bed = cfg.build()
    initial = park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()] = .82
    c = HeldCell(cfg,model,bed,initial)
    if c.support_n:
        raise ValueError('Unexpected teacher')
    servo = Support(wrist)
    goal = np.zeros(model.nq)
    for i,base in enumerate(w['desired'][:START]):
        if i:
            issued = servo.correct(w['nominal'][i],c.controller.history[-1][0])
            if not np.array_equal(issued[17:24],base[17:24]):
                raise ValueError('Different original left feedback')
        goal[c.pos] = base
        if error:=c.step(goal):
            raise ValueError((i,error))
    np.testing.assert_array_equal(c.data.qpos,w['qpos'][START])
    for k in KEYS:
        np.testing.assert_array_equal(c.trace[k],w[k][:START])
    previous = c.controller.history[-1][0]
    buffer = np.stack([features(h[0]) for h in c.controller.history[-500:]])
    for values in c.trace.values():
        values.clear()
    c.controller.history.clear()
    c.fields.clear()
    return c,servo,previous,buffer


def simulate(start,servo,last,buffer,w,model,gain):
    cell = clone(start)
    feedback = copy.deepcopy(servo)
    estimate,direction = model
    history = buffer.copy()
    error = None
    target = np.zeros(cell.model.nq)
    lo,hi = cell.model.actuator_ctrlrange.T
    delta = np.zeros(7)
    request = np.zeros(7)
    estimates = []
    for i,base in enumerate(w['nominal'][START:]):
        if i%20==0:
            bands = np.concatenate([history[-width:].mean(0) for width in (20,150,500)])
            heel = estimate(bands)[0]
            estimates.append(heel)
            request = gain*direction*np.clip(6.-heel,-5.,5.)
        delta += np.clip((request-delta)/85.,-.03,.03)
        left = feedback.correct(base,last)[17:24]
        issued = w['desired'][START+i].copy()
        if gain:
            raw = left+.001*delta
            issued[17:24] = base[17:24]+np.clip(raw-base[17:24],-.021,.021)
        elif not np.array_equal(issued[17:24],left):
            raise ValueError('Different control wrist')
        if not np.isfinite(issued).all() or (issued<lo-1e-7).any() or (issued>hi+1e-7).any():
            error = 'Outside actuator limits'
            break
        target[cell.pos] = issued
        try:
            error = cell.step(target)
        except (RuntimeError,ValueError,FloatingPointError) as exc:
            error = str(exc)
        if error:
            break
        last = cell.controller.history[-1][0]
        history[:-1] = history[1:]
        history[-1] = features(last)
    n = len(cell.trace['ctrl'])
    trace = {k:np.asarray(cell.trace[k][:n]) for k in KEYS}
    trace.update(desired=np.stack([h[6] for h in cell.controller.history[:n]]),estimate=np.array(estimates))
    if not gain:
        if error or n!=len(w['desired'])-START:
            raise ValueError('Incomplete control')
        for k in (*KEYS,'desired'):
            np.testing.assert_array_equal(trace[k],w[k][START:])
    supported = (trace['base_n']>.5)&(trace['heel_n']>.1)
    result = dict(steps=n,failure=error,gain=gain,unsupported=int((~supported).sum()),
                  final_unsupported=int((~supported[-500:]).sum()),heel_max_N=float(trace['heel_n'].max()),
                  heel_min_final_N=float(trace['heel_n'][-500:].min()),grip_min_N=float(trace['grip_n'].min()),
                  max_mrad=float(abs(trace['desired']-w['desired'][START:START+n]).max()*1000))
    return trace,result


def run(root,source,dest):
    torch.set_num_threads(1)
    model = learned(root)
    with np.load(source/'world.npz') as data:
        w = {k:data[k] for k in (*KEYS,'nominal','desired')}
    dest.mkdir(exist_ok=False)
    save(dest/'source.json',dict(autonomous=False,scope='late diagnostic only',start=START,source=str(source),
                                 world=digest(source/'world.npz'),calibration=digest(root/'heelobserver1.json'),
                                 direction=model[1].tolist()))
    initial = warm(source,w,root/'wrist7/wrist.pt')
    results = {}
    for key,gain in [('control',0.),('small',.025),('medium',.05),('repeat',0.)]:
        trace,row = simulate(*initial,w,model,gain)
        with (dest/(key+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
        results[key] = row
        print(source.name,key,row,flush=True)
    if results['control']!=results['repeat']:
        raise ValueError('Control changed')
    save(dest/'results.json',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','source','dest'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
