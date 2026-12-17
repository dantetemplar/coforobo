"""Pickup-only change of coordinates for the motor field. No trajectory lookup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.expert.cycle_audit import exercise
from coforobo.expert.v5 import indices, verify_runtime
from coforobo.policy.pickup_bc import park
from experiments.probes.cycle_field import Field, Pickup, scene
from experiments.student.grasp_eval import audit


class Retarget(Pickup):
    """Single episode. Map the learned field's nominal wrist to the observed tool."""

    def __init__(self, field, ids, model, anchor, *, recenter=False):
        super().__init__(field, ids)
        self.model = model
        self.data = mj.MjData(model)
        self.data.qpos[:] = park(model)
        self.anchor = np.asarray(anchor)
        joints = model.actuator_trnid[ids[14:21], 0]
        self.pos = model.jnt_qposadr[joints]
        self.vel = model.jnt_dofadr[joints]
        self.body = model.body("left_wrist_yaw_link").id
        self.jac = np.empty((6, model.nv))
        self.offset = None
        self.recenter = recenter
        self.lift = 0.0

    def wrist(self, q):
        m, d = self.model, self.data
        d.qpos[self.pos] = q
        mj.mj_kinematics(m, d)
        p = d.xpos[self.body].copy()
        r = d.xmat[self.body].reshape(3, 3).copy()
        # Fade in by distance from the parked posture, not by elapsed time.
        t = np.clip(np.linalg.norm(q - self.home) / 0.6, 0.0, 1.0)
        w = t * t * (3 - 2 * t)
        # Once the basket clears the mat, converge to a common carry pose.
        if self.recenter:
            u = np.clip((self.lift - 0.01) / 0.105, 0.0, 1.0)
            w *= 1 - u * u * (3 - 2 * u)
        rot = Rotation.from_rotvec(self.rotation * w).as_matrix()
        goal = self.anchor[:3] + w * self.shift + rot @ (p - self.anchor[:3])
        for _ in range(5):
            mj.mj_comPos(m, d)
            mj.mj_jacBody(m, d, self.jac[:3], self.jac[3:], self.body)
            j = self.jac[:, self.vel]
            err = Rotation.from_matrix(rot @ r @ d.xmat[self.body].reshape(3, 3).T).as_rotvec()
            jt = j.T
            step = jt @ np.linalg.solve(j @ jt + 1e-6 * np.eye(6), np.r_[goal - d.xpos[self.body], err])
            d.qpos[self.pos] += step
            mj.mj_kinematics(m, d)
        return d.qpos[self.pos] - q

    def forward(self, x):
        prev = x[:, 156:201][:, self.ids]
        if self.offset is None:
            if len(x) != 1:
                raise ValueError("Single-scene physical diagnostic only")
            self.initial = prev.clone()
            self.home = prev[0, 14:21].cpu().numpy().copy()
            self.context = scene(x.new_tensor(self.anchor)[None])
            pose = x[0, 201:208].cpu().numpy()
            self.shift = pose[:3] - self.anchor[:3]
            actual = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
            nominal = Rotation.from_quat(self.anchor[[4, 5, 6, 3]]).as_matrix()
            self.rotation = Rotation.from_matrix(actual @ nominal.T).as_rotvec()
            self.offset = x.new_zeros(7)
        if self.recenter:
            self.lift = max(self.lift, x[0, 203].item() - self.anchor[2] - self.shift[2])
        prev[:, 14:21] -= self.offset
        cmd = x.new_zeros(1, 36)
        cmd[:, :28] = self.field((prev - self.initial) * 3, self.context)
        q = prev[0, 14:21] + 0.1 * cmd[0, 14:21]
        offset = x.new_tensor(self.wrist(q.detach().cpu().double().numpy()))
        cmd[0, 14:21] += (offset - self.offset) * 10
        self.offset = offset
        return cmd, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--recenter", action="store_true")
    args = parser.parse_args()
    verify_runtime()
    model, _ = BareStation.draw(17980019).build()
    anchor = model.qpos0[-14:-7].copy()
    ids = indices(model)
    field = Field().cuda()
    field.load_state_dict(torch.load(args.weights, weights_only=True))
    field.eval()
    with args.out.open("x") as out:
        for seed in args.seeds:
            for adapt in (False, True) if args.paired else (True,):
                policy = Retarget(field, ids, model, anchor, recenter=args.recenter) if adapt else Pickup(field, ids)
                cell, failure = exercise(policy, seed, monotonic() + 240, 240)
                result = dict(seed=seed, retarget=adapt, recenter=adapt and args.recenter, **audit(cell, failure, 8000))
                print(json.dumps(result), file=out, flush=True)
                print(result, flush=True)


if __name__ == "__main__":
    main()
