"""Matched physical landing diagnostics only. Never an autonomous success.

Restore the exact 34.2 s learner state twice. Test only the effect of replacing
axis-wise correction clipping with a single scale for all seven corrections.
After a refused source command the *diagnostic* nominal is extended with the
training spline of the left arm. Other nominal axes hold their last value.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.carry_data import branch,Pair
from experiments.common.cell_teacher import save
from experiments.grip.radial_limit import radial
from experiments.common.stable_review import load
from experiments.grip.train_support import landmarks

DURATION = 2400


class Scaled(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,x):
        net = self.model
        z = ((x-net.mean)/net.scale).clamp(-5,5)
        context = net.modulate(z[...,:8])
        return context,context.sigmoid()*radial(net.feedback(z),3.)*7.


def drive(actual,prior,start,n=DURATION):
    if not len(actual):
        raise ValueError('Missing actual nominal')
    if len(actual)>=n:
        return actual[:n].copy()
    count = len(actual)
    t = start+np.arange(n)
    if abs(prior(t[:count])-actual[:,17:24]).max()>.001:
        raise ValueError('Unaligned prior')
    extension = np.tile(actual[-1],(n-count,1))
    # Match the last issued nominal on both sides of the extension boundary.
    extension[:,17:24] += prior(t[count:])-prior(t[count-1])
    result = np.vstack((actual,extension))
    if abs(np.diff(result,axis=0)).max()>.004:
        raise ValueError('Discontinuous diagnostic nominal')
    return result


def run(root,folder,wrist,scaled,student=None):
    c,servo,previous,goals,source,tick = branch(folder,wrist)
    if (tick!=34200 or not isinstance(servo,Pair) or c.support_n or c.domain.seed>=10**9
            or load(source/'initial.json')['wrist']!=digest(wrist)):
        raise ValueError('Expected paired development checkpoint')
    if student is not None:
        from experiments.common.support_net import Support
        if scaled:
            raise ValueError('Change only one factor')
        # Same EMA, angular offset, request and update alignment at the
        # intervention. Only the weights used in subsequent queries change.
        servo.left.net = Support(student).net
    if scaled:
        servo.left.net = Scaled(servo.left.net).eval()
    nominal = drive(goals,landmarks(root),tick-c.domain.rgb_lag_ms)
    failure = None
    q = np.zeros(c.model.nq)
    for base in nominal:
        command = servo.correct(base,previous)
        if abs(command[17:24]-base[17:24]).max()>.02100001:
            raise ValueError('Exceeded adjustment range')
        q[c.pos] = command
        failure = c.step(q)
        if failure:
            break
        previous = c.controller.history[-1][0]
    n = len(c.trace['ctrl'])
    w = {k:np.asarray(c.trace[k][:n]) for k in ('qpos','qvel','ctrl','base_n','heel_n','grip_n')}
    w['desired'] = np.stack([h[6] for h in c.controller.history[:n]])
    w['nominal'] = nominal[:n]
    recorded = min(n,len(goals))
    if not scaled and student is None:
        with np.load(source/'world.npz') as data:
            if recorded!=min(len(goals),DURATION):
                raise ValueError('Premature control refusal')
            for k,value in w.items():
                np.testing.assert_array_equal(value[:recorded],data[k][tick:tick+recorded])
    return w,failure,recorded


def metrics(w,failure,recorded):
    q = w['qpos']
    support = (w['base_n']>.5)&(w['heel_n']>.1)
    held = (w['grip_n']>.5).all(axis=1)
    yaw = 45.+Rotation.from_quat(q[-1,[57,58,59,56]]).as_euler('ZYX',degrees=True)[0]
    drift = np.linalg.norm(q[-500:,53:56]-q[-1,53:56],axis=1).max()*1000.
    stable = (len(q)==DURATION and not failure and held.all() and support[-500:].all()
              and -15.<yaw<-5. and drift<.25)
    return dict(local_only=True,stable=bool(stable),failure=failure,steps=len(q),recorded=recorded,
                extended=len(q)-recorded,yaw_deg=float(yaw),drift_last_500_mm=float(drift),
                grip_min_N=float(w['grip_n'].min()),unsupported_last_500=int((~support[-500:]).sum()),
                x_mm=float(q[-1,53]*1000),heel_N=float(w['heel_n'][-1]),base_N=float(w['base_n'][-1]))


def compare(root,folder,wrist,dest,student=None):
    torch.set_num_threads(1)
    info = load(folder/'source.json')
    if info['wrist']!=digest(wrist) or max(load(folder/'control/result.json')['exact_errors'].values())!=0.:
        raise ValueError('Missing verified replay')
    dest.mkdir(exist_ok=False)
    result = dict(seed=info['domain']['seed'],wrist=info['wrist'],source=info['source'],
                  scope='local only, may use offline nominal extension')
    traces = []
    if student:
        result['student_weights'] = digest(student)
    for mode in ('axis','student' if student else 'radial'):
        w,error,recorded = run(root,folder,wrist,mode=='radial',student if mode=='student' else None)
        traces.append(w)
        result[mode] = metrics(w,error,recorded)
        with (dest/(mode+'.npz')).open('xb') as f:
            np.savez_compressed(f,**w)
    a,b = traces
    n = min(len(w['qpos']) for w in traces)
    np.testing.assert_array_equal(a['nominal'][:n],b['nominal'][:n])
    changes = np.flatnonzero((a['desired'][:n]!=b['desired'][:n]).any(axis=1))
    same = int(changes[0]) if len(changes) else n
    if same<1:
        raise ValueError('No common control prefix')
    for k in a:
        np.testing.assert_array_equal(a[k][:same],b[k][:same])
    result.update(shared_nominal_ms=n,identical_ms=same)
    save(dest/'comparison.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','folder','wrist','dest'):
        p.add_argument(name,type=Path)
    p.add_argument('--student',type=Path)
    args = p.parse_args()
    compare(args.root,args.folder,args.wrist,args.dest,args.student)
