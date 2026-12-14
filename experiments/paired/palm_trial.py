"""Local prehension validation on unchanged learner nominal commands.

Run the palm network throughout the entire prehistory. Reject reuse of a
snapshot if ANY earlier goal would have changed. Inside the branch the palm
network and both usual residual controllers receive the last live packet.
No offline placement schedule, Jacobian or object features in the action.
"""
import argparse
import copy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch,Pair
from experiments.common.cell_teacher import save
from experiments.grip.palm_feedback import PalmFeedback
from experiments.common.physical_readout import clone
from experiments.feedback.pickup_height import START,LENGTH,KEYS,measure,simulate
from experiments.common.proprio import Packet
from experiments.common.proximal_gap import LINK
from experiments.common.stable_review import load


def prime(path,source,stop=START):
    net = PalmFeedback(path)
    with np.load(source/'world.npz') as data,np.load(source/'packets.npz') as packets:
        goals = data['nominal'][:stop]
        history = {k:packets[k][:stop] for k in Packet.__annotations__}
    if len(goals)!=stop or any(len(v)!=stop for v in history.values()):
        raise ValueError('Incomplete prior commands or sensor stream')
    for i,base in enumerate(goals[1:]):
        packet = Packet(**{k:v[i] for k,v in history.items()})
        if net.step(base,packet).any():
            return None,i+1
    return net,Packet(**{k:v[-1] for k,v in history.items()})


def modify(net,nominal,previous):
    adjusted = nominal.copy()
    adjusted[31:38] += net.step(nominal,previous)
    return adjusted


def live(start,feedback,last,goals,net):
    c = clone(start)
    pair = copy.deepcopy(feedback)
    model = c.model
    target = np.zeros(model.nq)
    lo,hi = model.actuator_ctrlrange.T
    finger = model.body(LINK).id
    tamper = model.body('tamper').id
    wrench = np.empty(6)
    normal,corrected = [],[]
    problem = None
    for base in goals:
        try:
            request = modify(net,base,last)
            if not np.isfinite(request).all() or (request<lo-1e-7).any() or (request>hi+1e-7).any():
                raise ValueError('Invalid palm request')
            actual = pair.correct(request,last)
            if not np.isfinite(actual).all() or (actual<lo-1e-7).any() or (actual>hi+1e-7).any():
                raise ValueError('Invalid actuator target')
            target[c.pos] = actual
            problem = c.step(target)
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            problem = str(exc)
        if problem:
            break
        last = c.controller.history[-1][0]
        load_n = 0.
        for j,contact in enumerate(c.data.contact):
            a,b = model.geom_bodyid[contact.geom]
            if (a==finger and b==tamper) or (a==tamper and b==finger):
                mj.mj_contactForce(model,c.data,j,wrench)
                load_n += wrench[0]
        corrected.append(request)
        normal.append(load_n)
    n = len(normal)
    trace = {k:np.asarray(c.trace[k][:n]) for k in KEYS}
    trace.update(normal=np.array(normal),nominal=goals[:n],refined=np.array(corrected),
                 desired=np.asarray([h[6] for h in c.controller.history[:n]]))
    for k in Packet.__annotations__:
        trace[k] = np.asarray([getattr(h[0],k) for h in c.controller.history[:n]])
    return trace,problem


def run(folder,wrist,palm,dest):
    torch.set_num_threads(1)
    info = load(folder/'source.json')
    c,pair,last,goals,source,tick = branch(folder,wrist)
    seeds = load(palm.parent/'fit.json')['seeds']
    if (tick!=START or len(goals)<LENGTH or info['wrist']!=digest(wrist) or not isinstance(pair,Pair)
            or c.support_n or c.domain.pulse or c.domain.seed>=10**9 or c.domain.seed in seeds):
        raise ValueError('Require a distinct ordinary pre-grasp checkpoint')
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'source.json',dict(autonomous=False,scope='paired prehension only, no extension',
                                 seed=c.domain.seed,world=info['hash'],wrist=info['wrist'],hand=info['hand'],
                                 source=str(source),folder=str(folder),palm=digest(palm),
                                 signals=digest(source/'packets.npz')))
    net,status = prime(palm,source)
    if net is None:
        result = dict(rejected=True,first_early_ms=status,reason='Incompatible checkpoint; feedback changed prefix')
        save(dest/'results.json',result)
        print(result,flush=True)
        return
    for k in Packet.__annotations__:
        np.testing.assert_array_equal(getattr(last,k),getattr(status,k))
    with np.load(source/'world.npz') as data:
        expected = {k:data[k][tick:tick+LENGTH] for k in (*KEYS,'nominal','desired')}
    results = dict(rejected=False)
    goals = goals[:LENGTH]
    for key in ('control','live','repeat'):
        if key=='live':
            trace,error = live(c,pair,last,goals,net)
            n = len(trace['normal'])
            changed = np.flatnonzero(np.any(trace['refined']!=goals[:n],axis=1)) if n else []
            prefix = int(changed[0]) if len(changed) else n
            results['common_ms'] = prefix
        else:
            trace,error = simulate(c,pair,last,goals)
            if error or len(trace['normal'])!=LENGTH:
                raise ValueError(('Invalid control',error))
            prefix = LENGTH
        for k,w in expected.items():
            np.testing.assert_array_equal(trace[k][:prefix],w[:prefix])
        row = measure(c.model,trace,c.domain.rgb_lag_ms,error)
        results[key] = row
        with (dest/(key+'.npz')).open('xb') as f:
            np.savez_compressed(f,**trace)
        print(key,row,flush=True)
    if results['control']!=results['repeat']:
        raise ValueError('Different control repeats')
    save(dest/'results.json',results)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','palm','dest'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
