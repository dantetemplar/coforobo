"""Offline causal substitutions on complete recorded finger-feedback histories.

Delay one raw measurement stream, preserving commands and other streams.
The observations themselves do not evolve in response. This is a network
sensitivity check, not a physical robustness or usefulness measurement.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_feedback import PadNet,channels
from experiments.common.stable_review import load
from experiments.grip.train_pad_feedback import bands,smooth

FIELDS = ('q','tau','touch')


def delayed(x,lag):
    if lag<0 or lag>=len(x):
        raise ValueError('History index out of bounds')
    return x[np.maximum(0,np.arange(len(x))-lag)]


@torch.no_grad()
def response(net,v):
    request = net(torch.as_tensor(bands(v),dtype=torch.float32)).numpy()
    if not np.isfinite(request).all():
        raise ValueError('Invalid drive')
    indices = np.flatnonzero(request.any(1))
    offset = np.zeros_like(request,dtype=np.float64)
    if len(indices):
        start = indices[0]
        offset[start:] = smooth(request[start:])
    return 1000.*offset


def difference(ref,other):
    active = np.flatnonzero(np.any(abs(other)>1.e-6,axis=1))
    peak = np.max(abs(other-ref),axis=1)
    return dict(max_change_mrad=float(peak.max()),at_action_ms=int(peak.argmax()+1),
                change_above_1mrad_ms=int((peak>1.).sum()),peak_mrad=abs(other).max(0).tolist(),
                first_ms=int(active[0]+1) if len(active) else None)


def audit(folder,models):
    info = load(folder/'initial.json')
    seed = info['domain']['seed']
    if info['scope']!='full-development' or 'intervention' in info or seed>=10**9:
        raise ValueError('Require ordinary development data')
    with np.load(folder/'world.npz') as data,np.load(folder/'packets.npz') as signals:
        goals = data['nominal'][1:]
        packet = {k:signals[k][:-1] for k in FIELDS}
    if len(goals)<58000 or any(len(v)!=len(goals) for v in packet.values()):
        raise ValueError('Incomplete recorded stream')
    probes = {}
    for path in models:
        if seed in load(path/'fit.json')['seeds']:
            raise ValueError('Training scene reused')
        net = PadNet().eval()
        net.load_state_dict(torch.load(path/'pad.pt',map_location='cpu',weights_only=True))
        original = channels(goals,**packet)
        ref = response(net,original)
        rows = {'base':difference(ref,ref)}
        for lag in (50,200):
            for k in (*FIELDS,'all'):
                variant = {key:delayed(v,lag) if k in ('all',key) else v for key,v in packet.items()}
                v = channels(goals,**variant)
                np.testing.assert_array_equal(v[:,:12],original[:,:12])
                rows[f'{k}_{lag}'] = difference(ref,response(net,v))
        probes[path.name] = dict(weights=digest(path/'pad.pt'),tests=rows)
        print(seed,path.name,[(k,round(v['max_change_mrad'],3),v['first_ms']) for k,v in rows.items()],flush=True)
    return dict(seed=seed,world=digest(folder/'world.npz'),packets=digest(folder/'packets.npz'),models=probes)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    records = [audit(folder,args.models) for folder in args.folders]
    if len(set(r['seed'] for r in records))!=len(records):
        raise ValueError('Duplicate scenes')
    result = dict(scope='offline network responses, not physical trials',records=records)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different sensitivity report')
    else:
        save(args.dest,result)
