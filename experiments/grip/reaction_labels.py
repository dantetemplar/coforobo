"""Offline auxiliary supervision for overloaded or unloaded heel contacts.

Uses the same physical load error as the HeldTamp teacher. It produces target
residuals for a regression on observed packets, not a sensor at deployment.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import lfilter

from experiments.common.policy import OUT
from experiments.grip.train_support import observed


def directions(m,angles):
    d = mj.MjData(m)
    jac = np.empty((6,m.nv))
    result = []
    for q in angles:
        d.qpos[7:52] = q
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_jacBody(m,d,jac[:3],jac[3:],m.body('left_hand_mount').id)
        result.append(-np.linalg.pinv(jac[:,23:30])[:,2])
    return np.stack(result)


def teach(folders):
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    rows = []
    for folder in folders:
        folder = Path(folder)
        meta = json.loads((folder/'initial.json').read_text())
        if 'intervention' in meta or meta['domain']['seed']>=1000000000 or 'hand' not in meta:
            raise ValueError('Require learner development record with raw packets')
        with np.load(folder/'world.npz') as data:
            ctrl = data['desired']
            nominal = data['nominal']
            heel, base = data['heel_n'], data['base_n']
        at = np.arange(36000,len(ctrl)-1,10)
        if not len(at):
            continue
        # First confirm landing in the offline judge, not in the actor.
        land = np.flatnonzero((base>.5)&(heel>.1)&(np.arange(len(ctrl))>30000))
        if not len(land):
            continue
        at = at[at>=land[0]]
        if not len(at):
            continue
        with np.load(folder/'packets.npz') as packets:
            x = observed(packets)[at]
        filtered = lfilter([.025],[1.,-.975],heel)
        offset = (ctrl[at-1,17:24]-nominal[at-1,17:24])*1000
        # 85 ms prediction under the teacher's bounded downward rate, in mm.
        next_mm = .085*np.clip(6.-filtered[at-1],-5.,5.)
        correction = directions(m,ctrl[at-1])*next_mm[:,None]
        target = (offset+correction).clip(-21.,21.)
        rows.append((np.column_stack((nominal[at][:,np.r_[14,17:24]],x)),target,at))
    return rows
