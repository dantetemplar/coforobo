"""Re-evaluate policy and judge from saved inputs. Does not assert hardware performance."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.stable.stable_actor import Actor
from experiments.common.press_cell import Station
from experiments.stable.late_score import grinding


def verify(folder,path,visual,gpu):
    info = json.loads((folder/'initial.json').read_text())
    if digest(path)!=info['actor'] or digest(visual)!=info['visual']:
        raise ValueError('Different weights')
    stats = json.loads((folder/'prefix.json').read_text())
    cfg = Station.from_record(info['domain'])
    m,_ = cfg.build()
    actor = Actor(path,visual,m.actuator_ctrlrange,gpu=gpu)
    with np.load(folder/'world.npz') as data:
        w = {k:data[k] for k in ('qpos','desired','ctrl','grip_n','fork_n','mat_n','pad_n','travel','basket_xyz',
                                 'steady','dose','force_vectors')}
        if 'wrist' in info:
            w['desired'] = data['nominal']
    with np.load(folder/'observations.npz') as src:
        rgb, signals, prior, ticks = [src[k] for k in ('rgb','sensors','previous','ticks')]
    np.testing.assert_array_equal(ticks, np.arange(len(ticks))*100+cfg.rgb_lag_ms)
    np.testing.assert_array_equal(w['desired'][ticks-1].astype('f'),prior)
    if len(w['ctrl'])!=stats['samples'] or len(rgb)!=stats['queries']:
        raise ValueError('Unexpected trial length')
    image = np.zeros((2,448,544,3),np.uint8)
    errors = []
    for t, frame, packet, last in zip(ticks,rgb,signals,prior,strict=True):
        image[:,192:336,160:336] = frame
        try:
            y = actor.act(dict(rgb=image,sensors=packet,previous=last))
        except ValueError as exc:
            if t!=len(w['desired']) or t!=ticks[-1] or str(exc)!=stats['failure']:
                raise
            break
        target = w['desired'][t:t+100]
        if len(target):
            errors.append(float(abs(y[:len(target)]-target).max()))
    peak = max(errors)
    if not np.isfinite(peak) or peak>1e-6:
        raise ValueError(f'Angular drift {peak}')
    result = grinding(w,cfg,stats['failure'],stats.get('return_tick'))
    if result!=json.loads((folder/'grinding.json').read_text()):
        raise ValueError('Different verdict')
    return dict(max_error_rad=peak,commands=len(w['desired'])-int(ticks[0]),frames=len(ticks),
                grinding=result['task_success'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','path','visual'):
        p.add_argument(name,type=Path)
    p.add_argument('--gpu',action='store_true')
    args = p.parse_args()
    report = verify(**vars(args))
    save(args.folder/'actor_replay.json',report)
    print(report)
