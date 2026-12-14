"""Check every training perturbation and its unmodified control before fitting."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.fine_features import fine
from experiments.common.finish_examples import calibration
from experiments.grip.grip_aug_data import augmented
from experiments.grip.grip_variants import perturb
from experiments.common.policy import OUT
from experiments.common.stable_review import load
from experiments.grip.stroke_data import assess


OFFSETS = {'xp':(.35,0.),'xm':(-.35,0.),'yp':(0.,.35),'ym':(0.,-.35)}


def grasp(model,state):
    d = mj.MjData(model)
    d.qpos[:] = state[:52]
    mj.mj_kinematics(model,d)
    hand = d.body('right_hand_mount')
    return hand.xmat.reshape(3,3).T @ (state[60:63]-hand.xpos)*1000


def screen(root,group,stroke,queries,model):
    zero = group/'zero'
    control = load(zero/'report.json')
    ref = Path(control['reference'])
    source = Path(control['source'])
    info = load(source/'initial.json')
    lag = info['domain']['rgb_lag_ms']
    start = control['prior']
    if (control['failure'] or control['autonomous'] or not control['matched_teacher'] or
            control['world']!=digest(source/'world.npz') or control['seed']!=info['domain']['seed']
            or control['seed']>=10**9 or ref not in queries or start!=5150+lag):
        raise ValueError('Invalid control')
    with np.load(zero/'trajectory.npz') as data:
        raw = dict(data)
    with np.load(ref/'labels.npz') as reference:
        for k in set(raw)&set(reference.files):
            np.testing.assert_array_equal(raw[k][start-3000:],reference[k])
    with np.load(source/'world.npz') as original:
        for k in ('qpos','qvel','desired','ctrl','grip_n','heel_n'):
            np.testing.assert_array_equal(raw[k][:start],original[k][40000:40000+start])
        np.testing.assert_array_equal(raw['nominal_prefix'],original['nominal'][40000:40000+start])
    rows = []
    for name,xy in OFFSETS.items():
        path = group/name
        info = load(path/'report.json')
        if (info['matched_teacher'] or info['autonomous'] or info['xy_mm']!=list(xy) or
                any(info[k]!=control[k] for k in ('seed','source','reference','prior','world','scope'))):
            raise ValueError('Unmatched grasp branch')
        with np.load(path/'trajectory.npz') as data:
            trial = dict(data)
        n = len(trial['qpos'])
        if info['steps']!=n or n<101+lag or any(len(x)!=n for k,x in trial.items() if k!='nominal_prefix'):
            raise ValueError('Invalid sensor history')
        for k in trial:
            np.testing.assert_array_equal(trial[k][:101+lag],raw[k][:101+lag])
        clock = np.arange(start)+40000-lag
        planned = perturb(model,raw['nominal_prefix'],clock,xy)
        np.testing.assert_array_equal(trial['nominal_prefix'],planned[:n])
        np.testing.assert_array_equal(planned[-3000:],raw['nominal_prefix'][-3000:])
        if not np.isfinite(trial['desired']).all() or abs(np.diff(trial['desired'],axis=0)).max()>.004:
            raise ValueError('Invalid actuator targets')
        row = dict(path=str(path),xy_mm=list(xy),seed=control['seed'],failure=info['failure'],accepted=False,
                   steps=n,sha256=digest(path/'trajectory.npz'))
        if n>start:
            measured = assess(trial,start)
            if any(info[k]!=v for k,v in measured.items()):
                raise ValueError('Mismatched physical measurements')
            change = grasp(model,trial['qpos'][start])-grasp(model,raw['qpos'][start])
            delta = np.asarray(measured['start_mm'])-control['start_mm']
            row.update(grasp_delta_mm=change.tolist(),start_delta_xy_mm=delta[:2].tolist(),
                       start_gap_mm=float(np.linalg.norm(delta[:2])),max_offset_mm=measured['max_offset_mm'],
                       unsupported_ms=measured['unsupported_ms'],peak_N=measured['peak_N'])
            if (not row['failure'] and measured['unsupported_ms']==0 and trial['grip_n'].min()>.5
                    and measured['max_offset_mm']<.5 and 50.<measured['peak_N']<115.):
                x,y = augmented(path,stroke,fine,queries)
                if x.shape!=(1500,280) or y.shape!=(1500,14) or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError('Invalid targets')
                row.update(accepted=True,labels=len(y),clipped_arm=int((abs(y[:,:7])>=40.).sum()))
        print(path,row['accepted'],row.get('start_gap_mm'),row.get('peak_N'),row['failure'],flush=True)
        rows.append(row)
    return rows


def audit(root):
    queries = [Path(p) for p in load(root/'fine6/fit.json')['sources']]
    if any(p.name.startswith('wstroke') for p in queries):
        raise ValueError('Held-out branch in training set')
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    stroke = calibration(root)[1]
    rows = [r for i in (0,2) for r in screen(root,root/f'var{i}',stroke,queries,m)]
    return dict(scope='training augmentation, not full trials',rows=rows,seeds=sorted(set(r['seed'] for r in rows)),
                training=[r['path'] for r in rows if r['accepted']])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = audit(args.root)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different augmentation')
    else:
        save(args.dest,result)
