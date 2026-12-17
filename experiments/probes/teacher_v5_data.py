"""Local opt-in reach BC warm start from audited Coffee300 train episodes only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from coforobo.env.bare import BareStation
from coforobo.expert.v5 import SCALE, indices, observation
from coforobo.expert.v5_scene import StationGeometry, coffee_state
from experiments.probes.coffee300 import validate_result


def prepare(episodes: list[Path],out: Path):
    # The caller owns the train split. Never glob a corpus containing held-out seeds.
    if not episodes:
        raise ValueError('Specify training episodes')
    m,_ = BareStation.draw(4217).build(fixed=True)
    names = [m.actuator(i).name for i in range(m.nu)]
    ids = indices(m)
    seeds = set()
    rows = []
    for path in episodes:
        info = json.loads((path/'result.json').read_text())
        validate_result(info)
        if info['seed'] in seeds or info['capture']['actuators']!=names:
            raise ValueError('Duplicate seed or incompatible actuator layout')
        seeds.add(info['seed'])
        table = pq.read_table(path/'rows.parquet',columns=['observation.state','privileged.object_pose',
                              'action','target.valid','privileged.seed']).slice(0,30)
        cols = {k:torch.tensor(table[k].to_pylist()) for k in table.column_names}
        if len(table)!=30 or not cols['target.valid'].all() or not (cols['privileged.seed']==info['seed']).all():
            raise ValueError('Incomplete 3 s reach prefix')
        state = cols['observation.state']
        prev = state[:,221:]
        model,bed = BareStation.from_record(info['domain']).build()
        station = StationGeometry(model,'cpu')
        with np.load(path/'render.npz') as render:
            if np.any(render['dose'][:len(table)]) or not np.allclose(
                    render['fields'][:len(table)],bed.surface(),rtol=0,atol=1e-8):
                raise ValueError('Reach BC expects an empty basket before dosing')
            travel = torch.tensor(render['qpos'][:len(table),station.travel],dtype=torch.float32)
        objects = cols['privileged.object_pose']
        scene = station.features(objects,travel)
        coffee = torch.from_numpy(coffee_state(bed)).expand(len(table),-1)
        x = observation(state[:,:45],state[:,45:90],state[:,155:221],prev,objects,scene,coffee)
        # Only the future command label is interpolated: interval 0..32 ms inclusive.
        targets = cols['action'].view(-1,10,45)
        end = targets[:,3].lerp(targets[:,4],.2)
        y = (end-prev)[:,ids]/SCALE
        rows.append((x.numpy(),y.numpy(),np.full(len(x),info['seed'],dtype=np.int64)))
    x,y,seed = (np.concatenate(parts) for parts in zip(*rows,strict=True))
    with out.open('xb') as f:
        np.savez_compressed(f,obs=x,actions=y,seed=seed)
    print(f'{len(seeds)} seeds, {len(x)} reach labels: {out}')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('episodes',nargs='+',type=Path)
    args = p.parse_args()
    prepare(args.episodes,args.out)
