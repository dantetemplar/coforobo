"""Offline fixed-history comparison of fine6, slopeNet1 and exitNet1.

Re-evaluate the exact encoder/filter input used at each right servo query.
This measures change in issued motor commands, not physical counterfactuals.
Intervals and commanded FK are post-hoc diagnostics, not network inputs.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.check_physical_readout import changed_rows
from experiments.common.compress_net import Hand,NOMINAL
from experiments.common.policy import OUT
from experiments.common.stable_review import load
from experiments.grip.train_compress import sensors
from experiments.grip.fine_features import fine


NAMES = ('fine6','slopeNet1','exitNet1')


def intervals(count,lag):
    # Disjoint partitions. The ending of a refused episode is never filled in.
    edges = [0,40000+lag,45000+lag,46200+lag,48200+lag,49950+lag,52100+lag,count]
    names = ('early','grasp','align','press','unload','exit','return')
    for key,a,b in zip(names,edges[:-1],edges[1:],strict=True):
        if a<count:
            yield key,slice(a,min(count,b))


@torch.no_grad()
def issued(model,x,base):
    if len(x)!=len(base):
        raise ValueError('Different history length')
    result = base[:,31:45].copy()
    offset = np.zeros(14)
    for i in range(1,len(base)):
        if (i-1)%10==0:
            features = np.concatenate((base[i,NOMINAL],x[i])).astype('f')
            target = model(torch.from_numpy(features))[1].numpy().astype(float)
        offset += np.clip((target-offset)/60.,-.14,.14)
        result[i] += .001*offset
    return result


def lever(model,base,right,rows):
    d = mj.MjData(model)
    body = model.body('right_hand_mount').id
    points = []
    for i in rows:
        d.qpos[7:52] = base[i]
        d.qpos[38:45] = right[i,:7]
        mj.mj_kinematics(model,d)
        points.append((d.xpos[body]+d.xmat[body].reshape(3,3) @ [.118,.099,0.])*1000.)
    return np.stack(points)


def compare(folder,models,robot,hashes):
    info = load(folder/'initial.json')
    seed = info['domain']['seed']
    if (info['scope']!='full-development' or info['hand']!=hashes['fine6']
            or 'intervention' in info or not 17452000<=seed<10**9):
        raise ValueError('Not a matched independent fine6 diagnostic')
    with np.load(folder/'world.npz') as data:
        nominal,desired = data['nominal'],data['desired']
    with np.load(folder/'packets.npz') as packets:
        x = sensors(packets,encoder=fine)
    commands = {key:issued(model,x,nominal) for key,model in models.items()}
    base = commands['fine6']
    # The independently reconstructed correction must match what was sent.
    # Simultaneously batched filtering can introduce float-rounding noise.
    error = float(abs(base[:,:7]-desired[:,31:38]).max())
    if error>1.e-8:
        raise ValueError(f'Filter mismatch: {error}')
    for right in commands.values():
        np.testing.assert_array_equal(right[:,7:],base[:,7:])
    table = {}
    for section,window in intervals(len(base),info['domain']['rgb_lag_ms']):
        rows = np.arange(window.start,window.stop,10)
        ref = lever(robot,nominal,base,rows)
        table[section] = dict(samples=window.stop-window.start)
        for name,right in commands.items():
            if name=='fine6':
                continue
            delta = np.max(abs(right[window,:7]-base[window,:7]),axis=1)*1000
            displacement = lever(robot,nominal,right,rows)-ref
            xy = np.linalg.norm(displacement[:,:2],axis=1)
            table[section][name] = dict(peak_mrad=float(delta.max()),p95_mrad=float(np.percentile(delta,95)),
                                        p95_xy_mm=float(np.percentile(xy,95)),max_xy_mm=float(xy.max()),
                                        p95_z_mm=float(np.percentile(abs(displacement[:,2]),95)))
    print(folder.name,'max baseline error rad',error,'mm p95',
          {k:[round(row[name]['p95_xy_mm'],4) for name in NAMES[1:]] for k,row in table.items()},flush=True)
    return dict(name=folder.name,seed=seed,steps=len(base),max_baseline_error_rad=error,windows=table)


def report(root):
    torch.set_num_threads(1)
    robot = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    paths = {name:root/name/'hand.pt' for name in NAMES}
    models = {k:Hand(v).model for k,v in paths.items()}
    weights = {k:torch.load(p,weights_only=True,map_location='cpu') for k,p in paths.items()}
    hashes = {k:digest(v) for k,v in paths.items()}
    for name in NAMES[1:]:
        changed_rows(weights['fine6'],weights[name])
    rows = [compare(root/f'{group}0_{i}',models,robot,hashes) for group in ('splay','slope') for i in range(4)]
    if len(set(r['seed'] for r in rows))!=len(rows):
        raise ValueError('Repeated scene')
    return dict(scope='identical real packet histories; command differences only, not success rates',
                hashes=hashes,records=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    output = report(args.root)
    if args.check:
        if output!=load(args.dest):
            raise ValueError('Different contrast')
    else:
        save(args.dest,output)
