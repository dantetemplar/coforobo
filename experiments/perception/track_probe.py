"""Held-out teacher-stream comparison. No scores for commanded geometry."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import Hand
from experiments.grip.council_error import diagnostic,WINDOWS
from experiments.common.finish_examples import calibration
from experiments.stable.pack_mean import MEMBERS
from experiments.common.policy import OUT
from experiments.grip.relative_press import RelativePress
from experiments.common.stable_review import load


def audit(root):
    torch.set_num_threads(1)
    models = {k:Hand(root/k/'hand.pt').model for k in (*MEMBERS,'mean7')}
    training = load(root/'mean7/fit.json')['train_seeds']
    baseline = load(root/'fine7a/fit.json')
    for key in ('track7','track7align'):
        folder = root/key
        info = load(folder/'fit.json')
        if any(info[k]!=baseline[k] for k in ('sources','seed','samples','updates','negative')):
            raise ValueError('Different supervision')
        state = torch.load(folder/'hand.pt',weights_only=True,map_location='cpu')
        if not state['tracking'] or not state['taxels'] or state['memory_ms']:
            raise ValueError('Expected tracking features')
        model = RelativePress().eval()
        model.load_state_dict(state['model'])
        models[key] = model
    stroke = calibration(root)[1]
    robot = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    rows = [diagnostic(root/f'ostroke{i}',models,robot,stroke,training) for i in range(4)]
    original = load(root/'council_error1.json')
    for w in WINDOWS:
        for k in ('xy_mm','z_mm','finger_mrad'):
            metric = {name:float(np.median([r['windows'][w][k][name] for r in rows])) for name in models}
            if metric['fine7a']!=original['median'][w][k]['fine7a']:
                raise ValueError('Different baseline')
            print(w,k,np.round([metric[n] for n in ('fine7a','track7','track7align')],4))
    return dict(scope='readout on teacher histories only; not a physical test',rows=rows,
                weights={k:digest(root/k/'hand.pt') for k in models})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different diagnostic')
    else:
        save(args.dest,result)
