"""Offline teacher only: query a held landing from a verified physical return.

The object is read for supervision, never moved or attached. The torso leans
before lowering to accommodate the wrist offset of the bare grasp. Keep the
source record intact and never count this as an autonomous rollout.
"""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from coforobo.env.bare import BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.scene.motion import ik
from coforobo.teacher.core import distribute
from coforobo.teacher.palm_press import smooth
from coforobo.util import digest, load, save


def reproduce(folder,*,landed=False):
    info = load(folder/'initial.json')
    cfg = BareStation.from_record(info['domain'])
    if cfg.seed>=10**9 or cfg.pulse or 'intervention' in info:
        raise ValueError('Only ordinary development data')
    if landed:
        report = load(folder/'result.json')
        if info['scope']!='heel-free-turn' or not report['landed'] or not report['through_return']:
            raise ValueError('Expected a supported autonomous landing')
    elif info['scope']=='bare-kinematic-training':
        report = load(folder/'training.json')
        if report['autonomous']:
            raise ValueError('Wrong source type')
    elif info['scope']=='heel-free-prefix':
        report = load(folder/'result.json')
        if not report['through_return']:
            raise ValueError('Missing physical return')
    else:
        raise ValueError('Different task')
    if report['failure'] or not report['return_tick'] or report['dose']!=1.:
        raise ValueError('Missing complete dose and return')
    m,bed = cfg.build()
    legacy = None
    if info.get('drives') == 'unitree_rl_lab':
        from coforobo_h2 import drives
        legacy = (m.actuator_gainprm[:,0].copy(), -m.actuator_biasprm[:,2].copy())
        drives.apply(m)
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg,m,bed,initial)
    if info.get('drives') == 'unitree_rl_lab':
        drives.sync_servo(m,c.controller.servo)
        if info.get('teacher_ff'):
            assert legacy is not None
            c.controller.servo.enable_teacher_feedforward(*legacy)
    goal = initial.copy()
    with np.load(folder/'world.npz') as data:
        if len(data['nominal'])!=(36300 if landed else 28200)+cfg.rgb_lag_ms:
            raise ValueError('Incomplete nominal')
        for command in data['nominal']:
            goal[c.pos] = command
            if error:=c.step(goal):
                raise ValueError(error)
        for k,v in c.trace.items():
            np.testing.assert_array_equal(v,data[k])
        np.testing.assert_array_equal(c.data.qpos,data['end_qpos'])
        np.testing.assert_array_equal(c.data.qvel,data['end_qvel'])
    return c


def plan(m,last,actual,center,yaw,lean,steps,ms):
    """Use only the teacher's current state to generate a smooth arm target."""
    scratch = mj.MjData(m)
    scratch.qpos[:] = last
    mj.mj_kinematics(m,scratch)
    mount = scratch.body('left_hand_mount')
    start = actual[53:56]
    att = Rotation.from_quat(actual[[57,58,59,56]])
    goal = Rotation.from_euler('z',yaw-45,degrees=True)
    relative = att.inv().apply(mount.xpos-start)
    wrist = att.inv()*Rotation.from_matrix(mount.xmat.reshape(3,3))
    if not isinstance(wrist, Rotation):
        raise TypeError('Invalid wrist transform')
    interp = Slerp([0.,1.],Rotation.concatenate([att,goal]))
    poses = [last.copy()]
    bounds = m.actuator_ctrlrange[17:24].T
    for u in np.linspace(0.,1.,steps+1)[1:]:
        rot = interp(u)
        q = poses[-1].copy()
        q[21] = last[21]+u*(lean-last[21])
        point = start+u*(center-start)+rot.apply(relative)
        orientation = rot*wrist
        if not isinstance(orientation, Rotation):
            raise TypeError('Invalid interpolated rotation')
        result = ik(m,q,'left','left_hand_mount',point,orientation.as_matrix(),
                    bounds=bounds,orientation_weight=.11,seed_weight=.00015)
        poses.append(result)
    return smooth(poses,ms)


def filter_turn(path,sigma):
    """Smooth offline IK corners without moving endpoints or changing fingers."""
    from scipy.ndimage import gaussian_filter1d
    if not 0.<sigma<=60.:
        raise ValueError('Invalid smoothing')
    result = path.copy()
    ids = np.r_[21,24:31]
    angles = path[:,ids]
    value = gaussian_filter1d(angles,sigma,axis=0,mode='nearest')
    x = np.linspace(0.,1.,len(angles))[:,None]
    u = x*x*(3.-2.*x)
    result[:,ids] = value+(1-u)*(angles[0]-value[0])+u*(angles[-1]-value[-1])
    result[[0,-1]] = path[[0,-1]]
    return result


def run(folder,dest,lean=.115,sink_mm=.25,sigma=0.):
    if not .05<=lean<=.18 or not 0.<=sink_mm<=.6:
        raise ValueError('Invalid training targets')
    dest.mkdir(exist_ok=False)
    save(dest/'source.json',dict(autonomous=False,scope='offline continuation from a loaded return',
                                 source=str(folder),world=digest(folder/'world.npz'),lean=lean,sink_mm=sink_mm,
                                 turn_smoothing_ms=sigma))
    c = reproduce(folder)
    start = len(c.trace['ctrl'])
    m = c.model
    print('Exact source',folder,start,flush=True)
    before = float(c.powder.surface().std()*1000.)
    stages = {}
    def last():
        q = m.qpos0.copy()
        q[c.pos] = c.prev
        return q
    def drive(name,path):
        stages[name] = len(c.trace['ctrl'])-start
        lo,hi = m.actuator_ctrlrange.T
        for q in path:
            if not np.isfinite(q).all() or (q[c.pos]<lo-1.e-7).any() or (q[c.pos]>hi+1.e-7).any():
                raise ValueError('Outside actuator limits')
            if error:=c.step(q):
                raise ValueError(error)
    failure = None
    try:
        drive('distribution',distribute(m,last(),1.65,1.))
        for name,z,count,ms in [('turn',1.19,64,2450),('lower',1.075,46,1850),
                                ('land',c.level_z-.001*sink_mm,22,1250)]:
            path = plan(m,last(),c.data.qpos.copy(),np.array([.415,.05,z]),-10.,lean,count,ms)
            if sigma and name=='turn':
                path = filter_turn(path,sigma)
            drive(name,path)
            if name=='lower':
                drive('settle',np.tile(last(),(350,1)))
        drive('hold',np.tile(last(),(750,1)))
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        failure = str(exc)
    end = len(c.trace['ctrl'])
    w = {k:np.asarray(v[start:end]) for k,v in c.trace.items()}
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f,allow_pickle=False,**w,nominal=[h[6] for h in c.controller.history[start:end]],
                            end_qpos=c.data.qpos,end_qvel=c.data.qvel)
    c.controller.history = c.controller.history[start:end]
    c.controller.save(dest/'packets.npz')
    rot = Rotation.from_quat(c.data.qpos[[57,58,59,56]])
    result = dict(autonomous=False,seed=c.domain.seed,exact=start,samples=end-start,stages=stages,
                  failure=failure,spread_before_mm=before,spread_after_mm=float(c.powder.surface().std()*1000.),
                  final_xyz_mm=(1000*c.data.qpos[53:56]).tolist(),spill=float(c.powder.lost),
                  yaw_deg=float(45.+rot.as_euler('ZYX',degrees=True)[0]),
                  tilt_deg=float(np.degrees(np.arccos(np.clip(rot.as_matrix()[2,2],-1.,1.)))))
    if end>start:
        result.update(grip_min_N=float(w['grip_n'].min()),handle_peak_N=float(w['handle_mat_n'].max()),
                      bottom_peak_N=float(w['base_n'].max()),bottom_min_last500_N=float(w['base_n'][-500:].min()))
    save(dest/'report.json',result)
    print(result,flush=True)
