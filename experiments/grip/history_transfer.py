"""Offline accounting of matched histories, strictly before nominal extension.

Replay the actuator readout from raw packets, including its whole warm-up.
Separate the extra joint correction from the base BC changing its own output
on diverging sensors. Project the commands for diagnostics only. This is a
telescoping decomposition of differences, not independent interventions.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import load_hand
from experiments.grip.history_pairs import metrics
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.grip.unload_probe import apply,wrist


@torch.no_grad()
def replay(model,source,branch,n):
    info = load(branch/'result.json')
    if info['hand']!=digest(model) or n>min(info['samples'],info['recorded']):
        raise ValueError('Different model or extended data')
    policy = load_hand(model)
    with np.load(source/'world.npz') as log,np.load(source/'packets.npz') as packets:
        warm = {k:packets[k][:45000] for k in Packet.__annotations__}
        goals = log['nominal'][:45000+n]
    with np.load(branch/'world.npz') as log,np.load(branch/'packets.npz') as packets:
        sensors = {k:packets[k][:n] for k in Packet.__annotations__}
        np.testing.assert_array_equal(log['nominal'][:n],goals[45000:])
        actual = packets['desired'][:n]
        state = log['qpos'][:n]
        load_n = log['tool_forces'][:n,2,2]
    for i,base in enumerate(goals[1:45000]):
        previous = Packet(**{k:v[i] for k,v in warm.items()})
        policy.correct(base,previous)
    previous = Packet(**{k:v[-1] for k,v in warm.items()})
    reference = actual.copy()
    generated = actual.copy()
    request = np.empty((n,7))
    trust = []
    def capture(_,args,output):
        trust.append(float(output))
    hook = policy.trust.register_forward_hook(capture)
    for i,base in enumerate(goals[45000:]):
        command = policy.correct(base,previous)
        generated[i,31:38] = command[31:38]
        generated[i,[39,42]] = command[[39,42]]
        reference[i,31:38] = base[31:38]+.001*policy.base.offset[:7]
        request[i] = policy.request
        previous = Packet(**{k:v[i] for k,v in sensors.items()})
    hook.remove()
    np.testing.assert_array_equal(actual,generated)
    # The first update with a 44999-sample prefix occurs on the second
    # command. No trust value is consumed in these analyses before then.
    trust = np.repeat(trust,10)
    if len(trust)<n-1:
        raise ValueError('Missing updates')
    return state,actual,reference,request,np.r_[np.nan,trust[:n-1]],load_n,policy.arms.model


def terms(m,base,trial):
    q,commands = base
    v,issued,reference = trial
    # Same held lever from baseline across both cases for all contrasts.
    p,r = wrist(m,q)
    lever = apply(r.transpose(0,2,1),1000*q[:,60:63]-p)
    def point(state,goal):
        pos,rot = wrist(m,state,goal)
        return pos+apply(rot,lever)
    frame = Rotation.from_quat(q[:,[57,58,59,56]]).inv().as_matrix()
    def rotate(x):
        return apply(frame,x)[:,:2]
    def commanded(goal):
        return rotate(point(q,goal))
    # Put the alternative right arm onto exactly the same other targets,
    # so left-hand differences are not attributed to the right servo.
    command1 = commands.copy()
    command1[:,31:38] = reference[:,31:38]
    command2 = command1.copy()
    command2[:,31:38] = issued[:,31:38]
    own = commanded(command1)-commanded(commands)
    extra = commanded(command2)-commanded(command1)
    rigid = point(v,None)
    tracking = rotate(rigid-1000*q[:,60:63])-own-extra
    slip = rotate(1000*v[:,60:63]-rigid)
    basket = rotate(1000*(q[:,53:56]-v[:,53:56]))
    target = metrics(q)[0][:,:2]
    actual = metrics(v)[0][:,:2]
    axes = actual-rotate(1000*(v[:,60:63]-v[:,53:56]))
    np.testing.assert_allclose(own+extra+tracking+slip+basket+axes,actual-target,rtol=0.,atol=1.e-8)
    return dict(baseline=target,trial=actual,difference=actual-target,extra=extra,base_response=own,
                total_command=own+extra,tracking=tracking,slip=slip,basket=basket,axis_change=axes)


def summarize(data,selected):
    x = data[selected]
    return dict(mean_mm=x.mean(0).tolist(),rms_mm=float(np.sqrt((x*x).sum(1).mean())))


def one(root,entry):
    folder = root/entry['name']
    info = load(folder/'branch/source.json')
    source = Path(info['source'])
    if info['tick']!=45000 or digest(source/'world.npz')!=info['hash'] or info['domain']['seed']!=entry['seed']:
        raise ValueError('Different source episode')
    for key in ('solo8','trusted'):
        for channel in ('world','packets'):
            if digest(folder/key/(channel+'.npz'))!=entry[key][channel]:
                raise ValueError('Different probe')
    n = entry['shared_unextended_ms']
    v,issued,ref,request,trust,load_n,m = replay(root/'griptime2/hand.pt',source,folder/'trusted',n)
    with np.load(folder/'solo8/world.npz') as log,np.load(folder/'solo8/packets.npz') as signals:
        q = log['qpos'][:n]
        base_n = log['tool_forces'][:n,2,2]
        cmd = signals['desired'][:n]
    end = entry['air_end_exclusive']
    times = np.arange(n)
    parts = terms(m,(q,cmd),(v,issued,ref))
    joint = (issued[:,31:38]-ref[:,31:38])*1000
    rows = {}
    for stage,mask in [('air',(times>=end-250)&(times<end)),('loaded',(base_n>.5)&(load_n>.5)),
                       ('high',(base_n>50.)&(load_n>50.)),('last',times>=n-250)]:
        if not mask.any():
            continue
        row = dict(samples=int(mask.sum()),trust=float(trust[mask].mean()),
                   extra_peak_mrad=float(abs(joint[mask]).max()),request_peak_mrad=float(abs(request[mask]).max()),
                   terms={k:summarize(v,mask) for k,v in parts.items()})
        for k in ('extra','base_response','total_command','tracking','slip','basket','axis_change'):
            # Exact signed contribution to the change in mean squared error.
            row['terms'][k]['contribution_mm2'] = float(np.mean(np.sum(
                parts[k][mask]*(parts['trial'][mask]+parts['baseline'][mask]),axis=1)))
        rows[stage] = row
    np.testing.assert_allclose(rows['air']['terms']['baseline']['rms_mm'],entry['solo8']['air']['rms_mm'],atol=1.e-9)
    print(folder.name,n,[round(rows['air']['terms'][k]['rms_mm'],4) for k in
                         ('baseline','trial','extra','base_response','tracking','slip')],flush=True)
    return dict(seed=entry['seed'],folder=folder.name,exact_replay=n,regions=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','pairs','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    source = load(args.pairs)
    if source['models']!=['fine8','griptime2'] or len(set(r['seed'] for r in source['rows']))!=12:
        raise ValueError('Expected matched diagnostic set')
    records = [one(args.root,r) for r in source['rows']]
    result = dict(scope='accounting on common physical traces only',pairs=digest(args.pairs),records=records)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different accounting')
    else:
        save(args.dest,result)
