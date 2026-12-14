"""Offline observability corpus, from free approach through loaded exit.

Only x is sensor data. Tool coordinates, true load and basket basis are
labels/diagnostics. Retain all available prefixes including entry refusals.
Do not treat teacher continuation and learner as independent resets.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.grip.grasp_motor import dynamics
from experiments.grip.pair_feedback import Arms
from experiments.common.stable_review import load

TEST = ('nstroke','mstroke','ostroke')
LAGS = (0,150,650,1600,2600)


def observations(data,at):
    begin = int(at.min())-max(LAGS)-50
    stop = int(at.max())
    if begin<0 or any(stop>len(data[k]) for k in ('q','dq','tau','touch')):
        raise ValueError('Missing prior packets')
    window = dynamics(*(data[k][begin:stop] for k in ('q','dq','tau','touch')))
    t = at[:,None]-np.array(LAGS)-begin
    sums = np.concatenate([np.zeros_like(window[:1]),window.cumsum(0)])
    return (sums[t]-sums[t-50])/50.


def gather(arm,folder,query,info):
    if query:
        tick = load(folder/'report.json')['prior']
        data = world = folder/'labels.npz'
    else:
        meta = load(folder/'initial.json')
        if 'intervention' in meta or meta['domain']['seed']!=info['seed'] or meta['domain']['pulse']:
            raise ValueError('Different learner history')
        data,world = folder/'packets.npz',folder/'world.npz'
        tick = info['teacher_from_ms']
        if digest(world)!=info['world']:
            raise ValueError('Different physics record')
    with np.load(data) as archive:
        signals = {k:archive[k] for k in ('q','dq','tau','touch')}
    offsets = np.arange(0,min(6951,len(signals['q'])-tick),25)
    if not len(offsets):
        raise ValueError('Missing stroke')
    at = tick+offsets
    x = observations(signals,at)
    q = signals['q'][at-1]
    with np.load(world) as log:
        state = log['qpos'][at-1]
        pressure = log['tool_forces'][at-1,2,2]
    np.testing.assert_array_equal(q[:,arm.order],state[:,arm.address])
    position,frame = [np.stack(s) for s in zip(*(arm.forward(a) for a in q),strict=True)]
    root = Rotation.from_quat(state[:,[4,5,6,3]]).inv()
    basket = Rotation.from_quat(state[:,[57,58,59,56]])
    xyz = state[:,[53,54,55,60,61,62]].reshape(-1,2,3)
    points = 1000*(np.einsum('nij,nhj->nhi',root.as_matrix(),xyz-state[:,None,:3])+arm.model.qpos0[:3])
    local = np.einsum('nhji,nhj->nhi',frame,points-position)
    basis = (root*basket).inv().as_matrix()
    projection = basis[:,None] @ frame
    distance = 1000*basket.inv().apply(xyz[:,1]-xyz[:,0])
    np.testing.assert_allclose(np.einsum('nij,nj->ni',basis,points[:,1]-points[:,0]),distance,atol=1.e-8)
    return dict(x=x,y=local,projection=projection,relative=distance,pressure=pressure,offset=offsets,
                seed=np.full(len(at),info['seed']),teacher=np.full(len(at),query))


def collect(root,dest):
    trained = [Path(s) for s in load(root/'fine8'/'fit.json')['sources'] if (Path(s)/'source.json').exists()
               and (Path(s)/'labels.npz').exists()]
    if len(trained)!=45 or len(set(trained))!=45:
        raise ValueError('Expected the supported pressure-query subset')
    tests = [root/f'{kind}{i}' for kind in TEST for i in range(4)]
    groups = [trained,tests]
    seeds = [[load(folder/'source.json')['seed'] for folder in group] for group in groups]
    if (set(seeds[0])&set(seeds[1]) or len(set(seeds[1]))!=12 or max(map(max,seeds))>=10**9):
        raise ValueError('Require disjoint development resets')
    arm = Arms()
    rows = []
    manifest = []
    for test,group in enumerate(groups):
        for folder in group:
            info = load(folder/'source.json')
            teacher = gather(arm,folder,True,info)
            folder_rows = [teacher]
            packets = Path(info['source'])/'packets.npz'
            if packets.exists():
                learner = gather(arm,packets.parent,False,info)
                for k in ('x','y','relative','projection'):
                    np.testing.assert_allclose(teacher[k][0],learner[k][0],rtol=0.,atol=1.e-9)
                folder_rows.append(learner)
            elif test or info.get('hand') or not folder.name.startswith('vstroke'):
                raise ValueError('Missing paired history')
            for row in folder_rows:
                row.update(test=np.full(len(row['seed']),bool(test)),group=np.full(len(row['seed']),len(manifest)))
                rows.append(row)
            manifest.append([str(folder),info['world'],digest(folder/'labels.npz'),digest(packets) if packets.exists() else 'missing'])
            print(folder.name,info['seed'],[len(row['x']) for row in folder_rows],flush=True)
    with dest.open('xb') as f:
        np.savez_compressed(f,manifest=np.asarray(manifest),lags=LAGS,
                            **{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    collect(**vars(p.parse_args()))
