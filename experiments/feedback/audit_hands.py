"""Audit both fast controllers against raw causal packets, without any scene geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.compress_net import load_hand
from experiments.common.support_net import Support
from experiments.common.proprio import Packet
from experiments.grip.refined_hand import RefinedHand


def combine(base,packet,left,right):
    a = left.correct(base,packet)
    b = right.correct(base,packet)
    result = base.copy()
    result[17:24] = a[17:24]
    result[31:38] = b[31:38]
    result[[39,42]] = b[[39,42]]
    if isinstance(right,RefinedHand):
        result[[41,43]] = b[[41,43]]
    return result


def check(folder,wrist,hand):
    torch.set_num_threads(1)
    info = json.loads((folder/'initial.json').read_text())
    if digest(hand)!=info['hand'] or digest(wrist)!=info['wrist']:
        raise ValueError('Different controllers')
    left = Support(wrist)
    right = load_hand(hand)
    with np.load(folder/'world.npz') as data:
        nominal,issued = data['nominal'],data['desired']
    with np.load(folder/'packets.npz') as data:
        signals = {k:data[k] for k in Packet.__annotations__}
    if any(len(s)!=len(issued) for s in signals.values()) or len(nominal)!=len(issued):
        raise ValueError('Truncated packet stream')
    predicted = np.empty_like(issued)
    predicted[0] = nominal[0]
    for i,base in enumerate(nominal[1:]):
        packet = Packet(**{k:v[i] for k,v in signals.items()})
        predicted[i+1] = combine(base,packet,left,right)
    np.testing.assert_array_equal(predicted,issued)
    if not np.isfinite(issued).all() or abs(np.diff(issued,axis=0)).max()>.004:
        raise ValueError('Unsafe goal stream')
    correction = 1000*abs(issued-nominal)
    report = dict(samples=len(issued),max_error=0.,packet_hash=digest(folder/'packets.npz'),
                  left_peak_mrad=float(correction[:,17:24].max()),
                  right_peak_mrad=float(correction[:,31:45].max()),
                  early_right_mrad=float(correction[:40000,31:45].max()))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','wrist','hand'):
        p.add_argument(key,type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = check(args.folder,args.wrist,args.hand)
    path = args.folder/'hands_replay.json'
    if args.check:
        if json.loads(path.read_text())!=result:
            raise ValueError('Different report')
    else:
        save(path,result)
    print(result,flush=True)
