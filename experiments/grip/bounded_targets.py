"""Offline approximation of infeasible angular labels, never an execution-time IK.

Compare both feasible readouts against the *same* original instruction at a
fixed wrist-local point, not at a simulator object. No motor range expansion.
Errors describe commanded FK only and need not equal actual grasp motion.
"""
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from experiments.common.policy import OUT

LIMIT = 40.


@lru_cache(maxsize=1)
def robot():
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    if m.nq!=52 or m.nu!=45:
        raise ValueError('Expected bare H2')
    return m


def constrain(base,raw):
    if base.shape!=(len(raw),22) or raw.shape!=(len(base),14) or not np.isfinite(raw).all():
        raise ValueError('Expected finite dual-arm nominal and right correction')
    output = raw.clip(-LIMIT,LIMIT)
    indices = np.flatnonzero(abs(raw[:,:7]).max(1)>LIMIT)
    if not len(indices):
        return output,dict(rows=0)
    m = robot()
    d = mj.MjData(m)
    hand = m.body('right_hand_mount').id
    jac = np.empty((6,m.nv))
    weight = np.array([1.,1.,1.,.04,.04,.018])
    regularizer = np.eye(7)*.003
    def pose(command,offset):
        d.qpos[21] = command[0]
        d.qpos[38:45] = command[8:15]+.001*offset
        mj.mj_kinematics(m,d)
        rot = d.xmat[hand].reshape(3,3).copy()
        return d.xpos[hand]+rot @ [.118,.099,0.],rot
    def error(target,current):
        spin = Rotation.from_matrix(target[1] @ current[1].T).as_rotvec()
        return 1000.*np.r_[target[0]-current[0],spin]
    errors = []
    for i in indices:
        reference = raw[i,:7]
        target = pose(base[i],reference)
        candidate = output[i,:7].copy()
        def objective(q):
            e = weight*error(target,pose(base[i],q))
            reg = regularizer @ (q-reference)
            return np.dot(e,e)+np.dot(reg,reg)
        before = error(target,pose(base[i],candidate))
        for _ in range(3):
            current = pose(base[i],candidate)
            mj.mj_comPos(m,d)
            mj.mj_jac(m,d,jac[:3],jac[3:],current[0],hand)
            j = jac[:,37:44]
            mat = np.vstack((weight[:,None]*j,regularizer))
            rhs = np.r_[weight*(j @ candidate+error(target,current)),regularizer @ reference]
            solved = lsq_linear(mat,rhs,bounds=(-LIMIT,LIMIT),method='bvls')
            if not solved.success or not np.isfinite(solved.x).all():
                raise ValueError('Infeasible label solver')
            if objective(solved.x)>=objective(candidate):
                break
            candidate = solved.x
        output[i,:7] = candidate
        errors.append([before,error(target,pose(base[i],candidate))])
    stats = np.asarray(errors)
    pos = np.linalg.norm(stats[:,:,:3],axis=2)
    tilt = np.linalg.norm(stats[:,:,3:5],axis=2)
    return output,dict(rows=len(indices),clip_project_p95_mm=np.percentile(pos,95,axis=0).tolist(),
                       clip_project_p95_tilt_mrad=np.percentile(tilt,95,axis=0).tolist())
