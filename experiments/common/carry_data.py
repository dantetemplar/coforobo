"""Exact filter / solver checkpoints of autonomous roll-ins; offline support experiments."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.common.cell_teacher import save
from experiments.bare.heel_data import restore
from experiments.bare.heel_net import Servo
from experiments.common.held_press import HeldCell
from experiments.common.press_cell import Station
from experiments.common.proprio import Packet
from experiments.common.stable_physics import checkpoint


def filters(c):
    controller = c.controller
    fusion = controller.fusion
    return dict(prev_v=controller.state.prev_v,prev_xyz=controller.state.prev_xyz,residual=controller.state.residual,
                slow=fusion.slow,rest=fusion.rest,filtered=fusion.filtered,fast=fusion.memory.fast,
                memory=fusion.memory.slow,relief=controller.servo.relief)


def left_policy(wrist):
    import torch
    from experiments.common.support_net import Support
    layout = torch.load(wrist,weights_only=True,map_location='cpu').get('layout','scalar')
    if layout not in ('scalar','vector'):
        raise ValueError('Unknown support layout')
    return Support(wrist) if layout=='vector' else Servo(wrist)


class Pair:
    def __init__(self,left,hand):
        from experiments.common.compress_net import load_hand
        self.left = left
        self.right = load_hand(hand)

    def correct(self,nominal,packet):
        from experiments.feedback.audit_hands import combine
        return combine(nominal,packet,self.left,self.right)


def hand_state(right):
    from experiments.grip.history_motor import HistoryMotor
    from experiments.grip.refined_hand import RefinedHand
    memory = {}
    if isinstance(right,RefinedHand):
        memory.update(right.filters())
        right = right.pressure
    if isinstance(right,HistoryMotor):
        memory.update(ring=right.history.ring,cursor=right.history.head,refinement=right.request,
                      correction=right.correction,output=right.output)
        right = right.base
    if right.memory is not None:
        memory.update(skin=right.memory.values,head=right.memory.offset)
    return dict(fast=right.fast,slow=right.slow,request=right.request,offset=right.offset,
                samples=right.samples,**memory)


def restore_hand(right,w):
    from experiments.grip.history_motor import HistoryMotor
    from experiments.grip.refined_hand import RefinedHand
    if ('digit_ema' in w)!=isinstance(right,RefinedHand):
        raise ValueError('Different digit layout')
    if isinstance(right,RefinedHand):
        right.restore(w)
        right = right.pressure
    if ('ring' in w)!=isinstance(right,HistoryMotor):
        raise ValueError('Different history layout')
    if isinstance(right,HistoryMotor):
        right.history.ring,right.history.head = w['ring'],int(w['cursor'])
        right.request,right.correction,right.output = w['refinement'],w['correction'],w['output']
        right = right.base
    for k in ('fast','slow','offset','request'):
        setattr(right,k,w[k])
    right.samples = int(w['samples'])
    if right.memory is not None:
        right.memory.restore(w['skin'],int(w['head']))


def collect(source,wrist,dest,tick=34200,*,hand=None):
    info = json.loads((source/'initial.json').read_text())
    cfg = Station.from_record(info['domain'])
    if (cfg.seed>=1000000000 or 'intervention' in info or tick%100 or digest(wrist)!=info.get('wrist')):
        raise ValueError('Require ordinary development data and matching feedback model')
    if info.get('hand')!=(digest(hand) if hand else None):
        raise ValueError('Different right feedback')
    with np.load(source/'world.npz') as data:
        nominal = data['nominal']
        expected = {k:data[k][:tick] for k in ('qpos','qvel','ctrl','grip_n','heel_n','base_n','dose','desired')}
    if len(nominal)<=tick:
        raise ValueError('No candidate state')
    dest.mkdir(exist_ok=False,parents=True)
    m,b = cfg.build()
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = HeldCell(cfg,m,b,initial)
    servo = left_policy(wrist)
    combined = Pair(servo,hand) if hand else servo
    goal = np.zeros(m.nq)
    for i,base in enumerate(nominal[:tick]):
        goal[c.pos] = combined.correct(base,c.controller.history[-1][0]) if i else base
        error = c.step(goal)
        if error:
            raise ValueError((i,error))
    np.testing.assert_array_equal(expected.pop('desired'),[h[6] for h in c.controller.history])
    for k,target in expected.items():
        np.testing.assert_array_equal(c.trace[k],target)
    with (dest/'filters.npz').open('xb') as f:
        np.savez(f,**filters(c),offset=servo.offset,request=servo.request,samples=servo.samples,
                 wrist_filtered=servo.filtered)
    if hand:
        with (dest/'right.npz').open('xb') as f:
            np.savez(f,**hand_state(combined.right))
    checkpoint(c,dest,tick)
    save(dest/'source.json',dict(source=str(source),hash=digest(source/'world.npz'),tick=tick,
                                 hand=info.get('hand'),hand_path=str(hand) if hand else None,
                                 domain=info['domain'],wrist=info['wrist'],prefix_exact=list(expected)))
    print(source,tick,'exact including feedback',flush=True)


def branch(folder,wrist):
    c,source,tick,_ = restore(folder)
    state = c.controller.state
    fusion = c.controller.fusion
    servo = left_policy(wrist) if wrist else None
    with np.load(folder/'filters.npz') as w:
        state.prev_v,state.prev_xyz,state.residual = w['prev_v'],w['prev_xyz'],w['residual']
        fusion.slow,fusion.rest,fusion.filtered = float(w['slow']),float(w['rest']),w['filtered']
        fusion.memory.fast,fusion.memory.slow = w['fast'],w['memory']
        c.controller.servo.relief = float(w['relief'])
        if servo is not None:
            servo.offset,servo.request = [(w[k] if w[k].ndim else float(w[k])) for k in ('offset','request')]
            servo.filtered,servo.samples = w['wrist_filtered'],int(w['samples'])
    meta = json.loads((folder/'source.json').read_text())
    if meta.get('hand'):
        hand = Path(meta['hand_path'])
        if digest(hand)!=meta['hand'] or not servo:
            raise ValueError('Missing paired correction')
        servo = Pair(servo,hand)
        with np.load(folder/'right.npz') as w:
            restore_hand(servo.right,w)
    with np.load(folder/'recent.npz') as w:
        previous = Packet(**{k:w[k][-1] for k in Packet.__annotations__})
        # When feeding corrected targets to step directly, the incoming
        # slew must start at the actual last corrected command.
        c.prev = w['desired'][-1].copy()
    with np.load(source/'world.npz') as w:
        nominal = w['nominal' if 'nominal' in w else 'desired'][tick:]
    return c,servo,previous,nominal,source,tick


def trial(folder,wrist,dest,mode,limit=11000,student=None):
    c,servo,previous,nominal,source,tick = branch(folder,wrist)
    if student is not None:
        if mode!='student':
            raise ValueError('Student is only for local corrective probes')
        from experiments.common.support_net import Support
        original = servo
        servo = Support(student)
        with np.load(folder/'recent.npz') as data, np.load(source/'world.npz') as w:
            packets = {k:data[k] for k in Packet.__annotations__}
            commands = w['nominal'][tick-len(packets['q']):tick]
        servo.samples = tick-len(commands)
        for j,command in enumerate(commands[1:]):
            servo.correct(command,Packet(**{k:v[j] for k,v in packets.items()}))
        if isinstance(original,Pair):
            original.left = servo
            servo = original
    if mode=='replay' and json.loads((folder/'source.json').read_text())['wrist']!=digest(wrist):
        raise ValueError('Wrong replay model')
    dest.mkdir(exist_ok=False,parents=True)
    failure = None
    q = np.zeros(c.model.nq)
    for i,base in enumerate(nominal[:limit]):
        if mode=='teacher':
            # Privileged expert labels only, not a sensor-only policy or a scored success.
            q[c.pos] = base
            if tick+i>=35500:
                c.support_n = 6.
        else:
            if c.support_n:
                raise ValueError('Forbidden support intervention')
            q[c.pos] = servo.correct(base,previous)
        try:
            failure = c.step(q)
        except (ValueError,RuntimeError,FloatingPointError) as error:
            failure = str(error)
        if failure:
            break
        previous = c.controller.history[-1][0]
    n = len(c.trace['ctrl'])
    world = {k:np.asarray(v[:n]) for k,v in c.trace.items()}
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,**world,nominal=nominal[:n],end_qpos=c.data.qpos)
    c.controller.save(dest/'packets.npz')
    errors = {}
    if mode=='replay':
        with np.load(source/'world.npz') as w:
            if n!=min(len(nominal),limit):
                raise ValueError('Replay length mismatch')
            for k in ('qpos','qvel','ctrl','grip_n','base_n','heel_n'):
                errors[k] = float(abs(world[k]-w[k][tick:tick+n]).max())
            if max(errors.values())>1e-8:
                raise ValueError(errors)
    result = dict(source=str(source),mode=mode,seed=c.domain.seed,tick=tick,samples=n,failure=failure,
                  exact_errors=errors,peak_heel_N=float(world['heel_n'].max()),
                  heel_N=float(world['heel_n'][-1]),base_N=float(world['base_n'][-1]),
                  grip_N=world['grip_n'][-1].tolist(),steps_available=len(nominal),
                  wrist=digest(wrist),student=digest(student) if student else None,scope='offline-branch')
    save(dest/'result.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('wrist',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('mode',choices=('capture','replay','student','teacher'))
    p.add_argument('--student',type=Path)
    p.add_argument('--hand',type=Path)
    args = p.parse_args()
    if args.mode=='capture':
        collect(args.source,args.wrist,args.dest,hand=args.hand)
    else:
        trial(args.source,args.wrist,args.dest,args.mode,student=args.student)
