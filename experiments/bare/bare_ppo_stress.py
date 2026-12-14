"""Paired physical intervention on an exact, previously unseen-at-training BC state.

One fresh field5 forecast per reset from recorded stereo and telemetry. A
controlled perturbation to the left wrist (not the tool) is external to the
actor. Live feedback and a matched quiet-sensor substitution are compared.
These are 300 ms counterfactual branches, never attempts or recovery credit.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareStation
from experiments.bare.bare_ppo_reset import start,KEYS
from experiments.bare.bare_residual import Motor
from experiments.common.cell_teacher import save
from experiments.common.physical_readout import clone
from experiments.bare.run_bare_ppo import policies,controller
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load

FORCES = (0.,-2.,-4.,-6.,-8.)
ON,OFF = 60,120


def warm(folder,c,actor,servo):
    with np.load(folder/'world.npz') as data:
        w = {k:data[k] for k in (*KEYS,'nominal')}
    with np.load(folder/'observations.npz') as data:
        observations = dict(data)
    goal = c.model.qpos0.copy()
    image = np.zeros((2,448,544,3),np.uint8)
    cut = 11700+c.domain.rgb_lag_ms
    for command in w['nominal'][:cut]:
        goal[c.pos] = command
        error = c.step(goal)
        if error:
            raise ValueError(error)
        servo.append(c.controller.history[-1][0])
    for key in KEYS:
        np.testing.assert_array_equal(c.trace[key],w[key][:cut])
    for i in range(118):
        image[:,192:336,160:336] = observations['rgb'][i]
        block = actor.act(dict(rgb=image,previous=observations['previous'][i],sensors=observations['sensors'][i]))
        t = int(observations['ticks'][i])
        np.testing.assert_array_equal(block,w['nominal'][t:t+100])
    if t!=cut or len(actor.buffer)!=2:
        raise ValueError('Different control cadence')
    blocks = [block]
    for active in actor.buffer:
        command = np.broadcast_to(blocks[-1][-1].astype('f'),(100,45)).astype(float).copy()
        command[:,actor.joints] = active
        blocks.append(command.clip(*actor.limits.T))
    forecast = np.vstack(blocks)
    np.testing.assert_array_equal(forecast,w['nominal'][cut:cut+300])
    # Trim only logs, keeping original 10 ms powder cadence.
    for key,rows in c.trace.items():
        del rows[:cut-cut%100]
    c.controller.history.clear()
    c.fields.clear()
    return forecast,cut,{k:w[k][cut:cut+300] for k in KEYS}


def simulate(start,forecast,policy,history,force,servo_type,period,substitute=None):
    c = clone(start)
    joint = c.model.body('left_hand_mount').id
    lo = len(c.trace['ctrl'])
    servo = servo_type(policy,c.model.actuator_ctrlrange)
    servo.samples = history.copy()
    q = c.model.qpos0.copy()
    packets = []
    error = None
    for i,block in enumerate(np.split(forecast,300//period)):
        action,_,_ = servo.adjust(block,c.prev)
        for j,command in enumerate(action):
            k = i*period+j
            c.data.xfrc_applied[joint,2] = force if ON<=k<OFF else 0.
            q[c.pos] = command
            try:
                error = c.step(q)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                error = str(exc)
            if error:
                break
            packet = c.controller.history[-1][0]
            packets.append(packet)
            servo.append(packet if substitute is None else substitute[k])
        if error:
            break
    n = len(c.trace['ctrl'])-lo
    trace = {k:np.asarray(c.trace[k][lo:lo+n]) for k in KEYS}
    trace['desired'] = np.stack([h[6] for h in c.controller.history[:n]])
    pads = trace['fork_pads_n']
    grip = trace['grip_n']
    w = trace['fork_n']
    held = n==300 and not error and (grip>.5).all() and (w[-50:]>.25).all()
    row = dict(samples=n,failure=error,held=bool(held),min_digit_N=float(grip.min()),
               max_fork_N=float(w.max()),dual_ms=int((pads.min(1)>.05).sum()))
    return row,trace,packets


def run(root,base,experiment,index):
    plan,model,vision,weights = policies(root,base,experiment)
    stress = load(root/'stress_plan.json')
    if (stress['seeds']!=plan['held'] or stress['forces']!=list(FORCES) or stress['interval']!=[ON,OFF]
            or stress['motor']!=digest(weights)):
        raise ValueError('Different stress plan')
    folder = root/f'bc{index}'
    seed = plan['held'][index]
    if load(folder/'initial.json')['domain']['seed']!=seed:
        raise ValueError('Different BC record')
    dest = root/f'stress{index}'
    dest.mkdir(exist_ok=False)
    cell = start(BareStation.draw(seed))
    actor = Actor(model,vision,cell.model.actuator_ctrlrange,gpu=True)
    servo_type,loader,period = controller(plan)
    policy = loader(weights,model,vision)
    zero = Motor().eval()
    servo = servo_type(policy,cell.model.actuator_ctrlrange)
    forecast,cut,ref = warm(folder,cell,actor,servo)
    quiet = None
    rows = []
    for j,force in enumerate(FORCES):
        records = {}
        traces = {}
        for mode,net in [('bc',zero),('rl',policy),('substituted',policy)]:
            record,trace,packets = simulate(cell,forecast,net,servo.samples,force,servo_type,period,
                                            substitute=quiet if mode=='substituted' else None)
            if j==0 and mode=='bc':
                for k,expected in ref.items():
                    np.testing.assert_array_equal(trace[k],expected)
            if j==0 and mode=='rl':
                quiet = packets
                if len(quiet)!=300:
                    raise ValueError('No complete quiet donor')
            if mode=='substituted':
                for k in trace:
                    np.testing.assert_array_equal(trace[k][:ON+1],traces['rl'][k][:ON+1])
                if j==0:
                    for k in trace:
                        np.testing.assert_array_equal(trace[k],traces['rl'][k])
                n = min(record['samples'],records['rl']['samples'])
                diff = abs(trace['desired'][:n]-traces['rl']['desired'][:n]).max(1)
                ids = np.flatnonzero(diff>1.e-9)
                record['first_change_ms'] = int(ids[0]) if len(ids) else None
                record['peak_change_mrad'] = float(diff.max()*1000.)
            traces[mode] = trace
            records[mode] = record
            with (dest/f'{j}_{mode}.npz').open('xb') as f:
                np.savez_compressed(f,**trace)
        rows.append(dict(force_N=force,records=records))
        print(seed,force,[(k,r['held'],round(r['min_digit_N'],2)) for k,r in records.items()],flush=True)
    save(dest/'results.json',dict(scope='physical counterfactual only',seed=seed,exact_prefix=cut,
                                  world=digest(folder/'world.npz'),motor=digest(weights),rows=rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','experiment'):
        p.add_argument(key,type=Path)
    p.add_argument('index',type=int,choices=range(4))
    run(**vars(p.parse_args()))
