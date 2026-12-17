"""Build transient curriculum states from *audited* free-base Warp integrations.

No new dataset release or video. The scripted controller runs here only, not
inside the student/actor. The saved servo input is the previous command, never
a reference for the next RL action.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from coforobo.env.bare import BareCell
from coforobo.expert.v5 import verify_runtime
from coforobo.expert.v5_scene import coffee_state
from experiments.probes import bare_dataset_stream as stream
from experiments.probes.coffee300 import candidates


def snapshot(cell):
    d,b = cell.data,cell.powder
    g = b.grains
    xyz = d.body('basket').xpos
    # Exactly the contact signal latched by the production teacher at this tick.
    tick = len(cell.trace['ctrl'])
    def last(key,shape=()):
        return cell.trace[key][-1] if tick else np.zeros(shape)
    loads = np.r_[last('grip_n',3),last('fork_pads_n',2),last('pad_n'),last('base_n'),
                  last('handle_mat_n'),last('park_n'),last('right_n',3),last('palm_n'),last('patch_n',7)]
    packets = np.zeros((64,7))
    if len(g.weight)>64 or not g.incoming.all():
        # Never use a reset that cannot be represented by the flight buffer.
        air = -1
    else:
        air = len(g.weight)
        packets[:air] = np.column_stack((g.xyz,g.velocity,g.weight))
    return dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),warm=d.qacc_warmstart.copy(),ctrl=d.ctrl.copy(),
                prev=cell.prev.copy(),touch=cell.bus.last_touch.copy().reshape(-1),loads=loads,
                status=np.array([cell.picked,cell.pressed_steps,cell.fill_steps,cell.stable,cell.returned,b.bound]),
                coffee=coffee_state(b),h=b.h.copy(),depth=b.depth.copy(),lost=b.lost,vel=b.vel.copy(),
                last=xyz.copy() if g.last is None else g.last.copy(),rotation=g.rotation.copy(),omega=g.omega.copy(),
                air=air,packets=packets,tick=tick)


def build(dest,ids):
    runtime = verify_runtime()
    dest.mkdir(parents=True,exist_ok=False)
    records = defaultdict(list)
    step = BareCell.step
    def collect(cell,*args,**kwargs):
        t = len(cell.trace['ctrl'])
        if t%100 in (0,33,67):
            records[cell.domain.seed].append(snapshot(cell))
        return step(cell,*args,**kwargs)

    def seal(folder,cell,cfg,params,branch,diagnosis,metrics,**kwargs):
        if not diagnosis['physical'] or cell.coffee_fault:
            raise ValueError('Unverified prefix')
        rows = records[cfg.seed]
        bank: dict[str, Any] = {k:np.asarray([row[k] for row in rows]) for k in rows[0]}
        bank['seed'] = cfg.seed
        bank['provenance'] = json.dumps(runtime)
        bank['diagnosis'] = json.dumps(diagnosis)
        bank['stages'] = json.dumps(branch['stages'])
        path = dest/f'{cfg.seed}.npz'
        with path.with_suffix('.tmp').open('xb') as f:
            np.savez_compressed(f,**bank)
        path.with_suffix('.tmp').rename(path)
        return {'tags':[]}

    tasks = [candidates(i,1,dest)[0] for i in ids]
    with patch.object(BareCell,'step',collect),patch.object(stream,'_save_episode',seal):
        reports = stream.run_clusters(tasks,teacher_io=True)
    print(json.dumps(reports,indent=2,default=str))
    if not any(dest.glob('*.npz')):
        raise RuntimeError('No valid curriculum bank')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    parser.add_argument('ids',type=int,nargs='+')
    args = parser.parse_args()
    build(args.dest,args.ids)
