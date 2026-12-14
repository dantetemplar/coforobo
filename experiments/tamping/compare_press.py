"""Matched corrective-branch diagnostics. These are never scored as full cycles."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save


def load(p):
    return json.loads(p.read_text())


def diagnostics(path,hand):
    info = load(path/'result.json')
    if info['autonomous'] or not info['projected'] or info['hand']!=digest(hand):
        raise ValueError('Different corrective policy')
    with np.load(path/'world.npz') as data:
        q = data['qpos']
        left = Rotation.from_quat(q[:,[57,58,59,56]])
        right = Rotation.from_quat(q[:,[64,65,66,63]])
        rel = left.inv().apply(q[:,60:63]-q[:,53:56])*1000
        tilt = np.degrees(np.arccos((left.inv()*right).as_matrix()[:,2,2].clip(-1.,1.)))
        loads = data['tool_forces']
        vertical = loads[:,2,2]
        active = vertical>.5
        peak = int(vertical.argmax())
        high = vertical>.85*vertical[peak]
        palm = float(-loads[high,0,2].sum()/vertical[high].sum()) if high.any() else 0.
        supported = (data['base_n']>.5)&(data['heel_n']>.1)
        failures = int(np.sum(active & ~supported))
        if failures!=info['unsupported_ms'] or vertical[peak]!=info['peak_N']:
            raise ValueError('Mismatched force history')
        offset = np.linalg.norm(rel[:,:2],axis=1)
        settled = peak>119 and np.ptp(rel[peak-119:peak+1,2])<.25
        complete = (not info['failure'] and 50.<vertical[peak]<115. and active.sum()>250 and
                    palm>.5 and not failures and np.all(data['grip_n']>.5) and settled and
                    np.all(tilt[active]<2.) and np.all(offset[active]<.5) and rel[-1,2]>8.)
        row = dict(local_only=True,completed_stroke=bool(complete),error=info['failure'],steps=len(q),
                   recorded=info['recorded'],extended=info['extended'],unsupported_ms=failures,
                   pressure_samples=int(active.sum()),peak_N=float(vertical[peak]),palm_share=palm,
                   peak_offset_mm=float(offset[active].max(initial=0.)),
                   max_tilt_deg=float(tilt[active].max(initial=0.)),settled=bool(settled),
                   exit_mm=float(rel[-1,2]))
        return row,q[0],data['nominal']


def compare(root,folders,pair,models):
    result = []
    for folder in folders:
        old = load(folder/'control/result.json')
        if not old['replay_errors'] or max(old['replay_errors'].values())!=0.:
            raise ValueError('Unverified prefix')
        cases = []
        for branch,model in zip(pair,models,strict=True):
            cases.append(diagnostics(folder/branch,root/model/'hand.pt'))
        np.testing.assert_array_equal(cases[0][1],cases[1][1])
        overlap = min(len(x[2]) for x in cases)
        np.testing.assert_array_equal(cases[0][2][:overlap],cases[1][2][:overlap])
        row = dict(seed=old['seed'],shared_nominal_ms=overlap,
                   **{key:case[0] for key,case in zip(pair,cases,strict=True)})
        result.append(row)
        print(folder.name,[(r[0]['completed_stroke'],round(r[0]['peak_N'],2),r[0]['error']) for r in cases])
    if len(set(r['seed'] for r in result))!=len(result):
        raise ValueError('Non-unique test source')
    return dict(models=models,branches=result,totals={key:sum(r[key]['completed_stroke'] for r in result) for key in pair})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('folders',type=Path,nargs='+')
    p.add_argument('--pair',nargs=2,default=['base2','cmp1'])
    p.add_argument('--models',nargs=2,default=['fine2','coupled1'])
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = compare(args.root,args.folders,args.pair,args.models)
    if args.check:
        if load(args.dest)!=result:
            raise ValueError('Different diagnostic comparison')
    else:
        save(args.dest,result)
    print(result['totals'])
