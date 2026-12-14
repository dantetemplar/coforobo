"""Offline sensitivity at first landing of a loaded portafilter.

Use the first measured support in the audit to sample/freeze input channels.
No deployment logic, no new physics verdict. Actual post-contact packets are
held fixed when calculating alternative commands, so downstream tool motion
must not be inferred from this contrast.
"""
import argparse
import copy
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.bare.heel_order import geometry,gaps,first
from experiments.common.press_cell import Station
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.common.support_net import Support

MODES = ('live','skin','finger','arm_tau','finger_skin','all')


def frozen(packet,ref,mode):
    if mode=='live':
        return packet
    if mode=='all':
        return ref
    if mode not in MODES:
        raise ValueError('Unknown substitution')
    q,tau,touch = packet.q.copy(),packet.tau.copy(),packet.touch.copy()
    if mode in ('finger','finger_skin'):
        q[31:38],tau[31:38] = ref.q[31:38],ref.tau[31:38]
    if mode=='arm_tau':
        tau[15:22] = ref.tau[15:22]
    if mode in ('skin','finger_skin'):
        touch[0] = ref.touch[0]
    return replace(packet,q=q,tau=tau,touch=touch)


def command_shift(m,scratch,state,original,substitute):
    """Change in commanded z for today's basket and heel lever, in mm."""
    link = m.body('left_hand_mount').id
    scratch.qpos[:] = state
    mj.mj_kinematics(m,scratch)
    heel = state[53:56]+Rotation.from_quat(state[[57,58,59,56]]).apply(m.geom('heel').pos)
    lever = np.stack([state[53:56],heel])
    lever = (lever-scratch.xpos[link]) @ scratch.xmat[link].reshape(3,3)
    def z(command):
        scratch.qpos[7:52] = command
        mj.mj_kinematics(m,scratch)
        return 1000.*(scratch.xpos[link,2]+lever @ scratch.xmat[link].reshape(3,3)[2])
    return z(substitute)-z(original)


def inspect(folder,weights,m,profile):
    info = load(folder/'initial.json')
    if (info['domain']['seed']>=10**9 or 'intervention' in info or info['domain']['pulse'] or
            info['wrist']!=digest(weights) or info['scope']!='full-development'):
        raise ValueError('Wrong wrist study input')
    with np.load(folder/'world.npz') as data:
        v = {k:data[k][:36200] for k in ('nominal','desired','heel_n','base_n','grip_n','qpos')}
    end = len(v['nominal'])
    ms = np.arange(end)
    heel = v['heel_n']>.1
    base = v['base_n']>.5
    t = first(ms,(ms>=34200)&(heel|base))
    if t is None or t<34300 or end<=t+1:
        raise ValueError('Missing precontact state')
    with np.load(folder/'packets.npz') as data:
        packets = {k:data[k][:end] for k in Packet.__annotations__}
    def read(i):
        return Packet(**{k:d[i] for k,d in packets.items()})
    servo = Support(weights)
    actual = np.empty((end,7))
    actual[0] = v['nominal'][0,17:24]
    for i in range(1,t):
        actual[i] = servo.correct(v['nominal'][i],read(i-1))[17:24]
    refs = {mode:copy.deepcopy(servo) for mode in MODES}
    before = read(t-1)
    drives = {mode:[] for mode in MODES}
    for i in range(t,end):
        packet = read(i-1)
        for mode,net in refs.items():
            value = net.correct(v['nominal'][i],frozen(packet,before,mode))
            drives[mode].append(value[17:24])
    actual[t:] = drives['live']
    np.testing.assert_array_equal(actual,v['desired'][:,17:24])
    loss = first(ms,(ms>=34200)&(v['grip_n'].min(1)<=.5))
    scratch = mj.MjData(m)
    responses = {}
    count = end-t
    for mode in MODES[1:]:
        variation = np.array(drives[mode])-actual[t:]
        if np.any(variation[0]):
            raise ValueError('Non-causal first command')
        shifts = []
        for j in sorted({min(d,count-1) for d in (50,100,200,400,600,count-1)}):
            idx = t+j
            desired = v['desired'][idx]
            other = desired.copy()
            other[17:24] = drives[mode][j]
            dz = command_shift(m,scratch,v['qpos'][idx],desired,other)
            shifts.append(dict(after_ms=j,base_delta_mm=float(dz[0]),heel_delta_mm=float(dz[1])))
        responses[mode] = dict(first_different_ms=first(ms[t:],(variation!=0.).any(1)),
                               peak_mrad=float(abs(variation).max()*1000),shifts=shifts)
    positions = gaps(v['qpos'][[t-50,t,end-1]],profile)
    print(folder.name,t,loss,[(k,round(a['peak_mrad'],3),round(a['shifts'][-1]['heel_delta_mm'],3))
                              for k,a in responses.items()],flush=True)
    return dict(name=folder.name,seed=info['domain']['seed'],world=digest(folder/'world.npz'),
                packets=digest(folder/'packets.npz'),exact=end,first_ms=t,heel_first=bool(heel[t]),
                first_both_ms=first(ms,(ms>=t)&heel&base),loss_ms=loss,
                gaps_heel_base_mm=positions.tolist(),before_grip_N=v['grip_n'][t-50:t].mean(0).tolist(),
                last_grip_N=v['grip_n'][-1].tolist(),responses=responses)


def study(root):
    torch.set_num_threads(1)
    model,_ = Station.from_record(load(root/'poolpair0_0/initial.json')['domain']).build()
    profile = geometry(model)
    wrist = root/'wrist7/wrist.pt'
    rows = [inspect(root/f'poolpair{group}_{i}',wrist,model,profile) for group in range(2) for i in range(4)]
    if [r['seed'] for r in rows]!=list(range(17701000,17701004))*2:
        raise ValueError('Different development cohort')
    return dict(scope='input sensitivity of wrist7 only, not a physical counterfactual',
                wrist=digest(wrist),records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = study(args.root)
    if args.check:
        if report!=load(args.dest):
            raise ValueError('Changed landing sensitivity')
    else:
        save(args.dest,report)
