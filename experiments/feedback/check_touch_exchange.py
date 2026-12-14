"""Independent packet-to-motor replay and paired outcome check for touch_exchange."""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.common.press_cell import Station
from experiments.common.proprio import Packet
from experiments.common.stable_review import load
from experiments.common.stable_score import cycle
from experiments.common.support_net import Support
from experiments.feedback.touch_exchange import START,STOP,models,streams


def expected_inputs(touch,donor,first,mode):
    # Row t-1 of the packet log is the prior input to the servo at t.
    expected = touch[:-1,1].copy()
    if mode=='exchange':
        start = first-1
        count = min(len(expected)-start,STOP-START)
        if count<=0:
            raise ValueError('No exchange interval')
        expected[start:start+count] = donor[:count]
    elif mode!='sham':
        raise ValueError('Unexpected mode')
    return expected


def inspect(root,dest,index,mode,source,other,donor):
    path = dest/f'{index}_{mode}'
    reference = root/source['name']
    meta = load(path/'initial.json')
    earlier = load(reference/'initial.json')
    stats = load(path/'prefix.json')
    if (meta['intervention']!='right-taxels-'+mode or meta['exchange_plan']!=digest(dest/'plan.json')
            or meta['reference']!=source['name'] or meta['counterpart']!=other['name']
            or any(meta[k]!=v for k,v in earlier.items())):
        raise ValueError('Different controller, setup or diagnostic inputs')
    first = START+source['lag']
    with np.load(path/'observations.npz') as live,np.load(reference/'observations.npz') as prior:
        for k in ('ticks','previous','sensors','rgb'):
            np.testing.assert_array_equal(live[k][:START//100+1],prior[k][:START//100+1])
    with np.load(path/'world.npz') as log,np.load(reference/'world.npz') as prior:
        world = dict(log)
        for k in ('qpos','qvel','ctrl','desired','nominal','depth','grip_n','heel_n','base_n','dose'):
            np.testing.assert_array_equal(world[k][:first],prior[k][:first])
        np.testing.assert_array_equal(world['nominal'][first:first+100],prior['nominal'][first:first+100])
    with np.load(path/'packets.npz') as log,np.load(reference/'packets.npz') as prior:
        packets = dict(log)
        for key in Packet.__annotations__:
            np.testing.assert_array_equal(packets[key][:first],prior[key][:first])
    n = len(world['ctrl'])
    if n<=first+100 or n!=stats['samples'] or any(len(p)!=n for p in packets.values()):
        raise ValueError('Missing post-intervention steps')
    received = np.load(path/'received.npy')
    rejected = len(received)-(n-1)
    if rejected not in (0,1) or (rejected and not stats['failure']):
        raise ValueError('Unaccounted servo call')
    expected = expected_inputs(packets['touch'],donor,first,mode)
    np.testing.assert_array_equal(received[:n-1],expected)
    # Check every applied command from raw packets, injecting into an isolated
    # copy only for the right correction. No runtime patch or world access.
    paths = models(root)
    left,right = Support(paths['wrist']),Hand(paths['hand'])
    predicted = world['nominal'].copy()
    for t,base in enumerate(world['nominal'][1:],1):
        obs = Packet(**{k:v[t-1] for k,v in packets.items()})
        predicted[t,17:24] = left.correct(base,obs)[17:24]
        touch = obs.touch.copy()
        touch[1] = expected[t-1]
        arm = right.correct(base,Packet(obs.q,obs.dq,obs.tau,obs.imu,touch))
        predicted[t,31:38] = arm[31:38]
        predicted[t,[39,42]] = arm[[39,42]]
    np.testing.assert_array_equal(world['desired'],predicted)
    cfg = Station.from_record(meta['domain'])
    result,lift = cycle(world,cfg,stats['failure'],stats['return_tick'],meta['bulk'])
    if result!=load(path/'result.json') or lift!=load(path/'lift.json'):
        raise ValueError('Different physical score')
    changed = np.max(abs(expected-packets['touch'][:-1,1]),axis=1)>0.
    if bool(changed.any())!=(mode=='exchange'):
        raise ValueError('Ineffective substitution')
    return dict(pass_diagnostic=result['success'],failure=result['failure'],samples=n,
                peak_N=float(world['tool_forces'][:,2,2].max()),changed_packets=int(changed.sum()),
                verified_servo_calls=n-1,rejected_unscored=rejected,world=digest(path/'world.npz'),
                received=digest(path/'received.npy')),predicted[first:first+100]


def verify(root,dest):
    torch.set_num_threads(1)
    records = []
    for i in (0,1):
        source,other,donor = streams(root,dest,i)
        sham,a = inspect(root,dest,i,'sham',source,other,donor)
        exchange,b = inspect(root,dest,i,'exchange',source,other,donor)
        difference = abs(a-b)
        changed = np.flatnonzero(difference.max(1)>0.)
        onset = int(changed[0]) if len(changed) else None
        if onset is not None:
            np.testing.assert_array_equal(a[onset,:31],b[onset,:31])
        row = dict(seed=source['seed'],prior_exact_ms=START+source['lag'],sham=sham,exchange=exchange,
                   first_change_within_100_ms=onset,max_first_chunk_right_mrad=float(1000*difference[:,31:].max()))
        print(row,flush=True)
        records.append(row)
    return dict(scope='post-selected causal diagnostic only',plan=digest(dest/'plan.json'),records=records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    report = verify(args.root,args.dest)
    output = args.dest/'audit.json'
    if args.check:
        if report!=load(output):
            raise ValueError('Different tactile comparison')
    else:
        save(output,report)
