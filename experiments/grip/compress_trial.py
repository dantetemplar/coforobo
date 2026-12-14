"""Local right servo tests; learner base targets to refusal, explicit offline extension thereafter.

Never a full policy test. The strict replay mode stops at the original final
recorded command. A longer local diagnostic uses only the mean BC supervision
as a nominal drive beyond refusal, never teacher alignment or sensor labels.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.common.finish_examples import calibration
from experiments.common.proprio import Packet
from experiments.grip.stroke_data import assess


def run(root,folder,wrist,dest,hand=None,*,project=False,donor=None,replay=False):
    info = json.loads((folder/'source.json').read_text())
    if info['wrist']!=digest(wrist) or info['tick']!=45000:
        raise ValueError('Different left policy or branch point')
    c,left,previous,goals,source,tick = branch(folder,wrist)
    dest.mkdir(exist_ok=False,parents=True)
    recorded = len(goals)
    original = json.loads((source/'initial.json').read_text()).get('hand')
    if replay and (not project or donor or not hand or digest(hand)!=original):
        raise ValueError('Require exact weights and ordinary packets for dual replay')
    if not hand and original:
        raise ValueError('Specify the original right policy for dual replay')
    if donor:
        if not project or not hand:
            raise ValueError('Require a projected diagnostic')
        with np.load(donor/'packets.npz') as data:
            tau,touch = data['tau'],data['touch']
        if len(tau)<7000 or json.loads((donor/'result.json').read_text())['seed']==c.domain.seed:
            raise ValueError('Require a different donor and a long observation history')
    if hand:
        import torch
        state = torch.load(hand,map_location='cpu',weights_only=True)
        if state.get('history_motor'):
            from experiments.grip.history_motor import HistoryMotor
            right = HistoryMotor(state)
        elif state.get('grasp_motor'):
            from experiments.grip.grasp_motor import GraspMotor
            right = GraspMotor(state)
        elif state.get('relative'):
            from experiments.grip.pair_feedback import PairFeedback
            right = PairFeedback(hand)
        else:
            right = Hand(hand)
        # Warm the student only from previous observations. No changes to the
        # stored physical state or to the starting commands.
        packet_file = source/'packets.npz' if original else folder/'recent.npz'
        with np.load(packet_file) as data, np.load(source/'world.npz') as log:
            packets = {k:data[k][:tick] for k in Packet.__annotations__}
            commands = log['nominal'][tick-len(packets['q']):tick]
        right.samples = tick-len(commands)
        for i,base in enumerate(commands[1:]):
            right.correct(base,Packet(**{k:v[i] for k,v in packets.items()}))
    if hand and not replay:
        _,stroke,_ = calibration(root)
        initial = 150+c.domain.rgb_lag_ms
        drive = np.tile(goals[initial-1],(len(stroke),1))
        drive[:,31:45] += stroke
        # Smooth the small difference between continuous actor and mean
        # supervision at the point where recorded goals are exhausted.
        end = recorded-initial
        if 0<end<len(stroke):
            taper = np.maximum(0.,1.-np.arange(len(stroke)-end)/100.)[:,None]
            drive[end:] += (goals[-1]-drive[end-1])*taper
            goals = np.vstack([goals,drive[end:]])
    failure = None
    q = np.zeros(c.model.nq)
    if c.support_n:
        raise ValueError('Privileged heel servo')
    for i,base in enumerate(goals):
        actual = left.correct(base,previous)
        if hand:
            # Keep the same nominal stream as the main BC, also for the
            # right model's left-context features. Residuals are disjoint.
            packet = previous
            if donor and i>0:
                index = min(i-1,len(tau)-1)
                packet = replace(previous,tau=tau[index],touch=touch[index])
            value = right.correct(base,packet)
            if project:
                actual[31:38] = value[31:38]
                actual[[39,42]] = value[[39,42]]
                lo,hi = c.model.actuator_ctrlrange.T
                if not np.isfinite(actual).all() or (actual<lo-1e-7).any() or (actual>hi+1e-7).any():
                    raise ValueError('Corrected motor target outside bounds')
            else:
                actual[31:45] = value[31:45]
        q[c.pos] = actual
        try:
            failure = c.step(q)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            failure = str(e)
        if failure:
            break
        previous = c.controller.history[-1][0]
    n = len(c.trace['ctrl'])
    trace = {k:np.asarray(v[:n]) for k,v in c.trace.items()}
    errors = {}
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,**trace,nominal=goals[:n],end_qpos=c.data.qpos)
    c.controller.save(dest/'packets.npz')
    if not hand or replay:
        with np.load(source/'world.npz') as data:
            if n!=recorded:
                raise ValueError('Truncated control replay')
            for k in ('qpos','qvel','ctrl','grip_n','heel_n','base_n','tool_forces'):
                errors[k] = float(abs(data[k][tick:tick+n]-trace[k]).max())
            if max(errors.values())>1e-8:
                raise ValueError(errors)
    result = dict(autonomous=False,scope='local correction on recorded/extended targets',
                  projected=project,donor=str(donor) if donor else None,
                  seed=c.domain.seed,samples=n,recorded=recorded,extended=max(0,n-recorded),
                  failure=failure,replay_errors=errors,hand=digest(hand) if hand else None,
                  **assess(trace,0))
    save(dest/'result.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','folder','wrist','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--hand',type=Path)
    p.add_argument('--project',action='store_true')
    p.add_argument('--donor',type=Path)
    p.add_argument('--replay',action='store_true')
    run(**vars(p.parse_args()))
