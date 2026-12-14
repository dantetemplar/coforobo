"""Bind fixed weight references for a future paired development experiment."""
import argparse
from pathlib import Path

import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.refined_hand import RefinedHand
from experiments.common.stable_review import load


def reference(path):
    return dict(file=str(path),sha256=digest(path))


def package(pressure,digits,palm=None):
    state = dict(layout='continuous-refinement-1',pressure=reference(pressure),digits=reference(digits),
                 palm=reference(palm) if palm is not None else None)
    net = RefinedHand(state)
    if net.samples!=0:
        raise ValueError('Nonempty initial state')
    return state


def write(dest,state,check=False):
    path = dest/'hand.pt'
    if not check:
        dest.mkdir(exist_ok=False,parents=True)
        with path.open('xb') as f:
            torch.save(state,f)
    actual = torch.load(path,weights_only=True,map_location='cpu')
    if actual!=state:
        raise ValueError('Different package')
    info = dict(scope='frozen development weights, no episode result',sha256=digest(path),**state)
    if check:
        if load(dest/'fit.json')!=info:
            raise ValueError('Changed composition')
    else:
        save(dest/'fit.json',info)
    print(dest,info['sha256'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('dest','pressure','digits'):
        p.add_argument(key,type=Path)
    p.add_argument('--palm',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    write(args.dest,package(args.pressure,args.digits,args.palm),args.check)
