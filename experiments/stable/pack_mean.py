"""Pack all three prescribed initializations into a single frozen network."""
import argparse
from pathlib import Path

import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.mean_hand import MeanPress
from experiments.common.stable_review import load


MEMBERS = ('fine7a','fine7b','fine7c')
SEEDS = (235789,335789,435789)


def training_split(paths):
    seeds = set()
    count = 0
    for folder in paths:
        folder = Path(folder)
        if (folder/'labels.npz').exists():
            record = load(folder/'report.json')
            if (record['autonomous'] or record['failure'] or record['unsupported_ms'] or
                    record['max_offset_mm']>=.5 or not 50.<record['peak_N']<115.):
                raise ValueError('Not a supported pressure label')
            seed = load(folder/'source.json')['seed']
            count += 1
        else:
            if not load(folder/'result.json')['success']:
                raise ValueError('Failed training expert')
            seed = load(folder/'initial.json')['domain']['seed']
        if seed>=17452000:
            raise ValueError('Unexpected diagnostic seed in fit')
        seeds.add(seed)
    if count!=39 or len(paths)!=43:
        raise ValueError('Changed collection')
    return sorted(seeds)


def pack(root,dest):
    torch.set_num_threads(1)
    network = MeanPress().eval()
    metadata = []
    for head,name,seed in zip(network.heads,MEMBERS,SEEDS,strict=True):
        folder = root/name
        info = load(folder/'fit.json')
        if info['seed']!=seed or not info['taxels'] or info['memory_ms'] or not info['rollins']:
            raise ValueError('Incorrect head')
        if metadata and any(info[k]!=metadata[0][k] for k in info if k not in (
                'seed','in_sample_arm_mrad','idle_max_mrad')):
            raise ValueError('Different supervision or fit settings')
        state = torch.load(folder/'hand.pt',weights_only=True,map_location='cpu')
        head.load_state_dict(state['model'])
        metadata.append(info)
    seeds = training_split(metadata[0]['sources'])
    hashes = [digest(root/name/'hand.pt') for name in MEMBERS]
    if len(set(hashes))!=3:
        raise ValueError('Duplicate weights')
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'hand.pt').open('xb') as f:
        torch.save(dict(model=network.state_dict(),taxels=True,mean_press=True),f)
    report = dict(architecture='three independent FinePress heads, equal mean',members=list(MEMBERS),
                  initializations=list(SEEDS),hashes=hashes,train_seeds=seeds,samples=metadata[0]['samples'],
                  negative=metadata[0]['negative'],hand=digest(dest/'hand.pt'))
    save(dest/'fit.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    pack(args.root,args.dest)
