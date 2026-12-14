"""Training-only local XY labels for observed deviation from teacher compliance.

A paired deviation already caused by the student's different command should
not be corrected twice. Compensate only for the remaining (tracking, grasp,
basket) deviation, assuming it varies slowly. This is a linearized teaching
hypothesis, not a simulator intervention or evidence of improved success.
"""
from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from experiments.common.policy import OUT
from experiments.grip.unload_probe import components


@lru_cache(maxsize=1)
def robot():
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    if m.nq!=52 or m.nu!=45:
        raise ValueError('Expected bare H2')
    return m


def compensation(terms,limit=.65):
    # All in the same basket frame, millimetres. Teacher actions already
    # include their centering correction, so retain their nonzero residual.
    raw,reference,command = terms[:,:3,:2].transpose(1,0,2)
    delta = command-(raw-reference)
    length = np.linalg.norm(delta,axis=1,keepdims=True)
    return delta*(limit/np.maximum(limit,length))


def project(model,states,commands,xy):
    # Translate in the basket plane while retaining angular target and
    # vertical stroke. Joint Jacobian is evaluated at the teacher command.
    normal = Rotation.from_quat(states[:,[57,58,59,56]])
    translation = normal.apply(np.column_stack((xy,np.zeros(len(xy)))))
    d = mj.MjData(model)
    jac = np.empty((6,model.nv))
    hand = model.body('right_hand_mount').id
    labels = []
    for frame,goal,delta in zip(states,commands,translation,strict=True):
        d.qpos[:] = frame[:52]
        d.qpos[7:52] = goal
        mj.mj_kinematics(model,d)
        mj.mj_comPos(model,d)
        mj.mj_jac(model,d,jac[:3],jac[3:],frame[60:63],hand)
        labels.append(np.linalg.pinv(jac[:,37:44])[:,:3] @ delta)
    return np.stack(labels)


def adjustments(folder,archive,at,start,length):
    m = robot()
    count = min(length,6900)
    result = np.zeros((length,7))
    ix = np.unique(np.r_[np.arange(0,count,10),count-1])
    with np.load(folder/'world.npz') as data:
        learner = data['qpos'][start+ix],data['desired'][start+ix]
    with np.load(archive) as data:
        teacher = data['qpos'][at[ix]],data['desired'][at[ix]]
    np.testing.assert_array_equal(learner[0][0],teacher[0][0])
    terms = components(m,learner,teacher)
    xy = compensation(terms)
    knots = project(m,learner[0],teacher[1],xy)
    dense = np.column_stack([np.interp(np.arange(count),ix,v) for v in knots.T])
    # Match the label bandwidth, not the delay of the measured image. Keep
    # final rejoin examples untouched and taper only at the training boundary.
    smoothed = gaussian_filter1d(dense,45.,axis=0,mode='nearest')
    if count>1:
        smoothed += 55.*np.gradient(smoothed,axis=0)
    bound = np.maximum(1.,np.max(abs(smoothed),axis=1,keepdims=True)/6.)
    fade = np.clip((6900-np.arange(count))/300.,0.,1.)
    result[:count] = smoothed/bound*fade[:,None]
    if not np.isfinite(result).all():
        raise ValueError('Invalid corrective labels')
    return result
