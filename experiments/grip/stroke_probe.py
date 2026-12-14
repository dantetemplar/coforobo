"""Offline alignment diagnostic. Does a mean motor correction preserve wrist geometry?"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.common.cell_teacher import save
from experiments.common.finish_examples import plan, calibration
from experiments.common.policy import OUT
from experiments.common.press_cell import Station


def relative(model,goals):
    data = mj.MjData(model)
    frames = []
    for q in goals:
        data.qpos[7:52] = q
        mj.mj_kinematics(model,data)
        left,right = [data.body(side+'_hand_mount') for side in ('left','right')]
        # Two points fixed to the wrist frames. Neither tracks the actual tool.
        basis = left.xmat.reshape(3,3)
        r = right.xmat.reshape(3,3)
        hand = right.xpos+r @ [.100,.0365,0.]
        frames.append(np.r_[1000*basis.T @ (hand-left.xpos),(basis.T @ r).ravel()])
    return np.stack(frames)


def probe(root,dest):
    calib = calibration(root)
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    all_rows = []
    for path in [root.parent/'hold_01'/f's{seed}' for seed in [831091,821041,821042]]+[root/'dagger1',root/'dagger2']:
        meta = json.loads((path/'initial.json').read_text())
        cfg = Station.from_record(meta['domain'])
        stages = meta['stages']
        with np.load(path/'telemetry.npz') as data:
            y = data['desired']
        start = y[stages['carry']]
        plant,_ = cfg.build()
        try:
            nominal = plan(plant,cfg,start,calib)
        except ValueError as exc:
            row = dict(source=path.name,failure=str(exc))
            all_rows.append(row)
            print(row,flush=True)
            continue
        # Compare matched normalized motor samples. No trajectory sent to a solver.
        a,b,c = [stages[k] for k in ('press','unload','rejoin')]
        j = np.r_[np.linspace(a,b,305,endpoint=False),np.linspace(b,c,385,endpoint=False)].round().astype(int)
        x = relative(m,nominal[255:945])
        y = relative(m,y[j])
        distance = np.linalg.norm(x[:,:3]-y[:,:3],axis=1)
        attitude = [Rotation.from_matrix(arr[:,3:].reshape(-1,3,3)) for arr in (x,y)]
        angle = np.degrees((attitude[0].inv()*attitude[1]).magnitude())
        row = dict(source=path.name,relative_position_mm=np.percentile(distance,[50,95,100]).tolist(),
                   relative_angle_deg=np.percentile(angle,[50,95,100]).tolist(),
                   near_unload_mm=float(distance[305]))
        print(row,flush=True)
        all_rows.append(row)
    save(dest,all_rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    probe(**vars(p.parse_args()))
