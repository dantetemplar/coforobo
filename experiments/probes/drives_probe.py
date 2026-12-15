"""Replay recorded heel-free commands on official H2 drive models (probe only).

The low-level h2_servo computes gravity/speed feedforward using its internal
model; sync_servo makes those gains equal to the actual drive model.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.env.bare import BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.util import load


def replay(folder, sync=True, acc_feed=False, teacher_ff=False):
    info = load(folder/'initial.json')
    cfg = BareStation.draw(info['domain']['seed'])
    m, bed = cfg.build()
    legacy_kp = m.actuator_gainprm[:, 0].copy()
    legacy_kd = -m.actuator_biasprm[:, 2].copy()
    changed = drives.apply(m)
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg, m, bed, initial)
    if sync:
        drives.sync_servo(m, c.controller.servo)
    if teacher_ff:
        c.controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
    dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]
    M = np.zeros((m.nv, m.nv))
    last_speed = None
    cmd = initial.copy()
    err = None
    last = (0, 0.)
    with np.load(folder/'world.npz') as d:
        w = dict(d)
    prev_g = initial[c.pos].copy()
    for i, g in enumerate(w['nominal']):
        cmd[c.pos] = g
        if acc_feed:
            speed = (g-prev_g)/.001
            acc = np.zeros_like(speed) if last_speed is None else (speed-last_speed)/.001
            last_speed = speed
            prev_g = g
            mj.mj_forward(m, c.data)
            mj.mj_fullM(m, c.data, M)
            tau = M[np.ix_(dofs, dofs)] @ acc
            c.data.qfrc_applied[:] = 0.
            c.data.qfrc_applied[dofs] = tau
        try:
            err = c.step(cmd)
        except Exception as exc:  # noqa: BLE001 - report any refusal
            err = str(exc)
        if i % 50 == 0 or err:
            ref = w['qpos'][min(i+1, len(w['qpos'])-1)]
            last = (i, float(np.abs(c.data.qpos-ref).max()))
        if err:
            break
    kp = float(m.actuator_gainprm[c.model.actuator('left_shoulder_pitch_joint').id, 0])
    return dict(seed=cfg.seed, drive_source='unitree_rl_lab', sync=sync, acc_feed=acc_feed, teacher_ff=teacher_ff,
                joints=len(changed), steps=len(c.trace['ctrl']),
                failure=err, max_err=last,
                grip_min=float(np.asarray(c.trace['grip_n']).min(1).min()) if c.trace['grip_n'] else None,
                arm_kp=kp)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--no-sync', action='store_true')
    p.add_argument('--acc-feed', action='store_true')
    p.add_argument('--teacher-ff', action='store_true')
    a = p.parse_args()
    res = replay(a.folder, not a.no_sync, a.acc_feed, a.teacher_ff)
    if a.out:
        a.out.write_text(json.dumps(res, indent=2))
    print(res)
