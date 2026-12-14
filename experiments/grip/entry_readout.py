"""Read the frozen pressure observer at recorded queries, not a rollout.

Analyse whether the correction direction contains the lateral error. The
basket orientation, relative displacement and inverse of the *linear readout*
are audit tools only; policy code never imports this module. Measurements
are compared in both root and basket frames, before clipping and smoothing.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grasp_motor import angular
from experiments.grip.history_motor import HistoryMotor,LAGS
from experiments.common.stable_review import load
from experiments.grip.stroke_observation import observations


def decode(output,mapping):
    if np.any(mapping[2]) or np.linalg.matrix_rank(mapping)!=2:
        raise ValueError('Expected lateral-only angular map')
    xy = output @ np.linalg.pinv(mapping[:2])
    np.testing.assert_allclose(xy @ mapping[:2],output,atol=1.e-8,rtol=0.)
    return xy


@torch.no_grad()
def inspect(folder,net,policy,training):
    meta = load(folder/'initial.json')
    seed = meta['domain']['seed']
    if (meta['hand']!=policy or meta['scope']!='full-development' or 'intervention' in meta or
            meta['domain']['pulse'] or seed in training or seed>=10**9):
        raise ValueError('Not an ordinary unseen development run')
    prefix = load(folder/'prefix.json')
    info = dict(name=folder.name,seed=seed,steps=prefix['samples'],failure=prefix['failure'],
                world=digest(folder/'world.npz'),packets=digest(folder/'packets.npz'))
    at = np.arange(45001,min(46601,prefix['samples']),10)
    if not len(at):
        return dict(**info,windows=[])
    with np.load(folder/'packets.npz') as sensor,np.load(folder/'world.npz') as data:
        x = observations({k:sensor[k] for k in ('q','dq','tau','touch')},at)
        q = sensor['q'][at-1]
        state = data['qpos'][at-1]
    np.testing.assert_array_equal(q[:,net.arms.order],state[:,net.arms.address])
    pos,frame = [np.stack(s) for s in zip(*(net.arms.forward(a) for a in q),strict=True)]
    obs = x.transpose(0,2,1,3).reshape(len(x),2,-1)
    mean,scale,mapping,_ = net.params
    sensors = ((obs-mean)/scale).reshape(len(at),2,len(LAGS),68).transpose(0,2,1,3)
    trust = net.trust(torch.from_numpy(sensors.clip(-5.,5.).astype('f'))).numpy()
    root = Rotation.from_quat(state[:,[4,5,6,3]]).inv()
    basket = Rotation.from_quat(state[:,[57,58,59,56]])
    dist = (state[:,60:63]-state[:,53:56])*1000.
    truth = root.apply(dist)[:,:2]
    direct = decode(angular(pos,frame,obs,*net.params),mapping)
    # Rotate both wrist inputs into the diagnostic basket frame and evaluate
    # the same frozen linear coefficients. This version is never deployed.
    rot = (root*basket).inv().as_matrix()
    aligned = decode(angular(pos @ rot.transpose(0,2,1),rot[:,None] @ frame,obs,*net.params),mapping)
    physical = basket.inv().apply(dist)[:,:2]
    windows = []
    for t in (45101,45501,45901,46201,46501):
        choose = (at>t-100)&(at<=t)
        if choose.sum()!=10:
            continue
        def avg(value):
            return value[choose].mean(0).tolist()
        windows.append(dict(end=t,physical_mm=avg(physical),root_mm=avg(truth),
                            estimate_root_mm=avg(direct),estimate_basket_mm=avg(aligned),
                            trust=avg(trust),weighted_mm=avg(trust[:,None]*direct)))
    print(folder.name,[(r['end'],np.round(r['root_mm'],3).tolist(),np.round(r['estimate_root_mm'],3).tolist(),
                        round(r['trust'],2)) for r in windows[-2:]],flush=True)
    return dict(**info,windows=windows)


def assess(root,names):
    torch.set_num_threads(1)
    path = root/'bothplus1/hand.pt'
    policy = torch.load(path,weights_only=True,map_location='cpu')
    weight = root/'griptime3/hand.pt'
    fit = load(weight.parent/'fit.json')
    if policy['pressure']!={'file':str(weight),'sha256':digest(weight)} or fit['hand']!=digest(weight):
        raise ValueError('Different nested feedback model')
    net = HistoryMotor(torch.load(weight,weights_only=True,map_location='cpu'))
    records = [inspect(root/name,net,digest(path),fit['seeds']) for name in names]
    if len(set(r['seed'] for r in records))!=len(records):
        raise ValueError('Repeated scene')
    return dict(scope='static pre-filter diagnostic only; not a simulated correction',
                hand=digest(path),pressure=digest(weight),records=records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('names',nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = assess(args.root,args.names)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Changed readout evidence')
    else:
        save(args.dest,result)
