"""Development diagnostics for the first full policies. Never select trials by success."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.press_cell import Station
from experiments.common.stable_score import cycle


def load(path):
    return json.loads(path.read_text())


def inspect(folder):
    meta = load(folder/'initial.json')
    stats = load(folder/'prefix.json')
    if meta['scope']!='full-development' or meta['requested']!=600 or 'intervention' in meta:
        raise ValueError('Not an ordinary full trial')
    cfg = Station.from_record(meta['domain'])
    if cfg.seed>=1000000000 or cfg.pulse:
        raise ValueError('Unexpected trial domain')
    with np.load(folder/'world.npz') as data:
        w = dict(data)
    result, lift = cycle(w,cfg,stats['failure'],stats['return_tick'],meta['bulk'])
    if result!=load(folder/'result.json') or lift!=load(folder/'lift.json'):
        raise ValueError('Different physical result')
    q = w['qpos']
    if len(q)!=stats['samples'] or len(q)!=len(w['desired']):
        raise ValueError('Missing commands')
    with np.load(folder/'observations.npz') as src:
        conf = src['min_activation']
        tick = src['ticks']
        if len(tick)!=stats['queries']:
            raise ValueError('Missing queries')
        np.testing.assert_array_equal(tick,np.arange(len(tick))*100+cfg.rgb_lag_ms)
        goal = w['nominal'] if 'nominal' in w else w['desired']
        np.testing.assert_array_equal(goal[tick-1].astype('f'),src['previous'])
        changes = np.max(abs(goal-w['desired']),axis=1)*1000
    basket = Rotation.from_quat(q[:,[57,58,59,56]])
    tool = Rotation.from_quat(q[:,[64,65,66,63]])
    rel = basket.inv().apply(q[:,60:63]-q[:,53:56])*1000
    tilt = np.degrees(np.arccos((basket.inv()*tool).as_matrix()[:,2,2].clip(-1,1)))
    offset = np.linalg.norm(rel[:,:2],axis=1)
    vertical = w['tool_forces'][:,2,2]
    active = vertical>.5
    support = (w['base_n']>.5) & (w['heel_n']>.1)
    above = np.flatnonzero(q[:,62]-q[0,62]>.090)
    first = above[0] if len(above) else len(q)
    approach = {}
    for threshold in (20,10,5,0,-5,-10):
        near = np.flatnonzero(rel[first:,2]<threshold)
        if len(near):
            at = int(first+near[0])
            approach[str(threshold)] = dict(at=at,offset_mm=rel[at,:2].tolist(),tilt_deg=float(tilt[at]),
                                            heel=float(w['heel_n'][at]),base=float(w['base_n'][at]))
    detail = dict(peak_N=float(vertical.max()),pressure_samples=int(active.sum()),
                  min_heel_N=float(w['heel_n'][active].min()) if active.any() else None,
                  max_offset_mm=float(offset[active].max()) if active.any() else None,
                  unsupported_ms=int((active & ~support).sum()),
                  end_position_mm=rel[-1].tolist(),on_descent=approach,
                  max_feedback_mrad=float(changes.max()),max_feedback_at=int(changes.argmax()),
                  min_activation=float(conf.min()),min_activation_at=int(tick[conf.argmin()]))
    return dict(seed=cfg.seed,trial=folder.name,success=result['success'],failure=result['failure'],
                grinding=lift['grinding'],lift=lift['through_lift'],lift_issues=lift['errors'],
                samples=len(q),diagnostics=detail,hash=digest(folder/'world.npz'))


def review(root,plan):
    spec = load(plan)
    seeds = spec['seeds']
    if not spec['no_retries'] or len(set(seeds))!=len(seeds):
        raise ValueError('Expected disjoint first attempts')
    actor = digest(root/spec['version']/'actor.pt')
    visual = digest(root/spec.get('visual','visual1')/'visual.npz')
    wrist = digest(root/spec['wrist']/'wrist.pt') if spec['wrist'] else None
    hand = digest(root/spec['hand']/'hand.pt') if spec.get('hand') else None
    rows = []
    for i,seed in enumerate(seeds):
        folder = root/(spec['name']+str(i))
        meta = load(folder/'initial.json')
        if (meta['actor']!=actor or meta['visual']!=visual or meta.get('wrist')!=wrist or meta.get('hand')!=hand
                or meta['domain']['seed']!=seed):
            raise ValueError('Different trial from plan')
        row = inspect(folder)
        print(row['trial'],row['success'],row['samples'],row['failure'],row['diagnostics']['peak_N'],flush=True)
        rows.append(row)
    return dict(plan=digest(plan),actor=actor,wrist=wrist,records=rows,
                counts={name:sum(r[name] for r in rows) for name in ('grinding','lift','success')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('plan',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = review(args.root,args.plan)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different review')
    else:
        save(args.dest,result)
    print(result['counts'])
