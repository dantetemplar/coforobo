"""Posterior diagnostic: does grasp feedback reappear on return to the mat?

Measurements on prior complete-length development recordings, not new trials.
All times are offline reporting windows; identical nominal streams and raw
packets in each model comparison. Delays affect telemetry, not own commands.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.pad_negatives import stale
from experiments.grip.palm_feedback import PalmNet
from experiments.common.stable_review import load
from experiments.grip.train_pad_feedback import history
from experiments.grip.train_palm_feedback import prediction


SOURCES = ('aligned0_2','balance0_3','council0_3','tangent0_1','tuned1','visible0_2')


def describe(drive):
    if len(drive)<58000 or not np.isfinite(drive).all():
        raise ValueError('Missing terminal history')
    peak = np.max(abs(drive),axis=1)
    early = peak[:39999]
    grasp = peak[39999:42999]
    tail = peak[42999:]
    return dict(pre_max_mrad=float(early.max()),grasp_max_mrad=float(grasp.max()),
                post_max_mrad=float(tail.max()),post_peak_ms=int(tail.argmax()+43000),
                post_above_001_ms=int((tail>.01).sum()))


def read_model(folder):
    info = load(folder/'fit.json')
    net = PalmNet().eval()
    net.load_state_dict(torch.load(folder/'palm.pt',map_location='cpu',weights_only=True))
    return net,dict(train=info['seeds'],evidence=info['measurements'],palm=digest(folder/'palm.pt'))


def evaluate(root,models):
    nets,metadata = zip(*(read_model(f) for f in models),strict=True)
    if len(set(f.name for f in models))!=len(models) or any(t['evidence']!=metadata[0]['evidence'] or
            t['train']!=metadata[0]['train'] for t in metadata):
        raise ValueError('Not a matched training collection')
    rows = []
    for name in SOURCES:
        folder = root/name
        x,seed = history(folder)
        if seed in metadata[0]['train'] or seed in {r['seed'] for r in rows}:
            raise ValueError('Scene overlap')
        results = {}
        for model,net in zip(models,nets,strict=True):
            record = {}
            for lag in (0,50,200):
                values = x if not lag else stale(x,np.arange(len(x)),lag,(12,30))
                record[str(lag)] = describe(prediction(net,values))
            results[model.name] = record
            print(name,model.name,[(k,round(v['pre_max_mrad'],3),round(v['grasp_max_mrad'],3),
                                   round(v['post_max_mrad'],3)) for k,v in record.items()],flush=True)
        rows.append(dict(name=name,seed=seed,world=digest(folder/'world.npz'),
                         sensors=digest(folder/'packets.npz'),results=results))
    return dict(scope='offline command comparison on long recordings only',models=dict(zip(
        (m.name for m in models),metadata,strict=True)),records=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('models',type=Path,nargs='+')
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.root,args.models)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Changed palm command diagnostic')
    else:
        save(args.dest,result)
