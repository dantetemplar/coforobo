"""Offline Ψ₀ label and TRACE ONNX interface checks. Never an autonomous run.

Uses the released H2-native reference contract in QinnyuLan/SONIC_unitree_h2
(dc7656cd4d454ad878e23ff55f7335e3600dc213), observations.hpp, policy_parameters.hpp
and main.cpp. References contain future motion for offline diagnostics ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import deque
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from coforobo_h2.proprio import BODY, JOINTS, actuator_map

ROOT = Path('out/sonic_h2_check')
ROBOT = Path('out/wbc_pickup_h2.xml')
VAL = 'unifolm_sonic_lerobot_val.zip'
SHA = {
    VAL: '3d264d6454d59e83be5dadaa17f122b732a8c6cb86a2429c33c1f4fc912fc4b7',
    'model_decoder.onnx': '6d44817fc666d83537df0caac13a8d46fb1574f0283bdb7e7b9f12e839474433',
    'model_encoder_full.onnx': 'c0938bb3da2f9b10d3e3a518ede0fd5d77b5c4c23a7fbc3c6c2fcddbf1cbac48',
    'g1_original.onnx': '013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3',
    'g1_v1_1.onnx': 'fb97de22819b2057b41459802128d91723d91a25f0ad73e7bfc41a9cf8365bae',
}
# Network joint index -> H2 DDS index, NOT the order of the 45 MJ actuators.
ORDER = np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,5,11,16,23,4,10,17,24,18,25,19,26,20,27,21,28])
DEFAULT = np.array([-.312,-.312,0,0,0,0,0,0,0,.669,.669,.2,.2,-.363,-.363,.2,-.2,0,0,0,0,.6,.6,0,0,0,0,0,0])
SCALE = np.array([.45,.45,.2,.45,.45,.2,.45,.45,.2,.45,.45,.3375,.3375,.4125,.4125,.3375,.3375,
                  .11875,.11875,.3375,.3375,.3375,.3375,.3375,.3375,.3125,.3125,.3125,.3125])


def checked(name):
    path = ROOT/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA[name]:
        raise ValueError(f'Wrong artifact: {name}')
    return path


def network(name):
    ort = import_module('onnxruntime')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    net = ort.InferenceSession(str(checked(name)),opts,providers=['CPUExecutionProvider'])
    def run(x):
        y = net.run(None,{'obs_dict':np.asarray(x,dtype=np.float32)[None]})[0][0]
        if not np.isfinite(y).all():
            raise FloatingPointError(name)
        return y
    return run


def encoder_input(q,dq,relative,branch):
    """Ten 100 ms spaced samples. Root matrix first two columns, row-major."""
    selector,width,offset = {'h2':(0,1751,590),'g1':(3,1751,590),
                             'original':(0,1762,601),'v1_1':(0,1751,584)}[branch]
    x = np.zeros(width,np.float32)
    x[0] = selector
    if selector==0:
        x[1] = 1
    x[4:294] = q[:,ORDER].ravel()
    x[294:584] = dq[:,ORDER].ravel()
    x[offset:offset+60] = np.broadcast_to(relative[:,:2].ravel(),(10,6)).ravel()
    return x


def episodes():
    import pyarrow.parquet as pq
    with ZipFile(checked(VAL)) as z:
        prefix = VAL[:-4]+'/'
        meta = json.loads(z.read(prefix+'meta/info.json'))
        if meta['fps']!=30 or meta['total_episodes']!=9:
            raise ValueError('Wrong Ψ₀ metadata')
        names = meta['features']['observation.state']['names']
        actions = meta['features']['action']['names']
        cols = ['observation.state','action','action.body_token','action.body_token_v1_1']
        for file in sorted(n for n in z.namelist() if n.startswith(prefix+'data/') and n.endswith('.parquet')):
            table = pq.ParquetFile(io.BytesIO(z.read(file))).read(columns=cols,use_threads=False)
            obs,cmd,v10,v11 = [np.asarray(c.to_pylist(),dtype=np.float32) for c in table.columns]
            # Use named columns, including the ankle and right index/middle permutations.
            q = np.zeros((len(obs),45),np.float32)
            q[:,:29] = obs[:,[names.index(j) for j in BODY[:29]]]
            q[:,15:29] = cmd[:,[actions.index(j) for j in BODY[15:29]]]
            q[:,31:] = cmd[:,[actions.index(j) for j in JOINTS[31:]]]
            stationary = not np.ptp(q[:,:15],axis=0).any() and not cmd[:,28:].any()
            yield Path(file).stem,q,v10,v11,stationary


def labels():
    trace = network('model_encoder_full.onnx')
    original = network('g1_original.onnx')
    newer = network('g1_v1_1.onnx')
    rows = []
    for name,q,v10,v11,stationary in episodes():
        row = dict(name=name,frames=len(q),stationary=stationary)
        if stationary:
            # Hypothesis derived on episode 0, unchanged on all other static-base episodes.
            # Dynamic episodes lack the measured root orientation; do not assume identity.
            vel = np.diff(q,axis=0,append=q[-1:])*30
            def encode(fn,mode):
                values = []
                for t in range(len(q)):
                    idx = np.minimum(t+3*np.arange(10),len(q)-1)
                    values.append(fn(encoder_input(q[idx],vel[idx],np.eye(3),mode)))
                return np.stack(values)
            h,g,n = encode(trace,'g1'),encode(original,'original'),encode(newer,'v1_1')
            for k,a,b in [('trace_original',h,g),('trace_label10',h,v10),('trace_label11',h,v11),
                          ('nvidia11_label11',n,v11)]:
                row[k] = dict(exact=int(np.all(a==b,axis=1).sum()),equal_values=int((a==b).sum()),
                              mae=float(abs(a-b).mean()),max_error=float(abs(a-b).max()))
        print(row,flush=True)
        rows.append(row)
    if len(rows)!=9:
        raise ValueError('Incomplete data')
    return rows


def make_robot(fixed):
    spec = mj.MjSpec.from_file(str(ROBOT))
    if fixed:
        spec.delete(spec.joint('floating_base_joint'))
    else:
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE,size=[0.,0.,.1],name='ground')
    m = spec.compile()
    m.opt.timestep = .001
    m.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if len(drives.apply(m))!=31 or m.nu!=45 or m.neq or m.nq!=(45 if fixed else 52):
        raise ValueError('Unexpected H2 assembly')
    return m


def addresses(m):
    joints = m.actuator_trnid[np.argsort(actuator_map(m)),0]
    return m.jnt_qposadr[joints],m.jnt_dofadr[joints]


def stand():
    # TRACE leg preset. Use our open-arm park posture instead of
    # the TRACE arm preset, which collides with the hip on this Dex3 model.
    from coforobo.policy.pickup_bc import park
    m = make_robot(False)
    q = park(m)[addresses(m)[0]]
    q[[0,6,3,9,5,11]] = [-.10,-.10,.25,.25,-.15,-.15]
    return q


def decoder_input(token,history,q,dq,omega,gravity,previous):
    frame = (omega.copy(),q[ORDER]-DEFAULT,dq[ORDER],previous.copy(),gravity.copy())
    if not history:
        history.extend([frame]*10)
    else:
        history.append(frame)
    return np.concatenate([token,*(np.concatenate(block) for block in zip(*history,strict=True))])


def follow(m,enc,dec,qref,fps,*,seconds,token_log=None):
    """Robot and ground only. No coffee equipment, grasp or task score."""
    from coforobo.physics import SplitStep
    physics = SplitStep()
    free = m.nq==52
    pos,vel = addresses(m)
    data,ref = mj.MjData(m),mj.MjData(m)
    data.qpos[pos] = qref[0]
    mj.mj_forward(m,data)
    if free:
        # Align the lowest actual sole sphere two millimetres above the floor
        # at initialization only. No elastic support or later state edits.
        feet = [m.body(side+'_ankle_pitch_link').id for side in ('left','right')]
        ids = np.isin(m.geom_bodyid,feet)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)
        data.qpos[2] += .002-np.min(data.geom_xpos[ids,2]-m.geom_size[ids,0])
        mj.mj_forward(m,data)
    ref.qpos[:] = data.qpos
    initial_z = float(data.qpos[2]) if free else 0.
    dref = np.diff(qref,axis=0,append=qref[-1:])*fps
    ids = [m.body(side+'_hand_mount').id for side in ('left','right')]
    history = deque(maxlen=10)
    previous = np.zeros(29)
    order = actuator_map(m)
    records = []
    collision = failure = None
    saturation = 0
    steps = min(round(seconds*50),int(len(qref)*50/fps))
    for i in range(steps):
        t = i/50
        if free:
            rot = data.body('pelvis').xmat.reshape(3,3).T
            omega = data.qvel[3:6]
        else:
            rot = np.eye(3)
            omega = np.zeros(3)
        ideal = np.minimum(np.floor((t+.1*np.arange(10))*fps+1.e-7).astype(int),len(qref)-1)
        now = ideal[0]
        if token_log is None:
            token = enc(encoder_input(qref[ideal],dref[ideal],rot,'h2'))
        else:
            token = token_log[now]
        x = decoder_input(token,history,data.qpos[pos],data.qvel[vel],omega,-rot[:,2],previous)
        action = dec(x).astype(float)
        previous = np.clip(action,-6.,6.)
        # Head and fingers are separate teacher channels, not inferred by TRACE.
        goal = qref[now].copy()
        goal[ORDER] = DEFAULT+SCALE*previous
        ctrl = goal[order]
        data.ctrl[:] = ctrl.clip(*m.actuator_ctrlrange.T)
        saturation += int((ctrl!=data.ctrl).any() or (action!=previous).any())
        for _ in range(20):
            physics.begin(m,data)
            physics.finish(m,data)
            if data.warning.number.any() or not np.isfinite(data.qpos).all():
                raise FloatingPointError('Invalid simulation')
            if collision is None:
                for c in data.contact:
                    if 0 not in m.geom_bodyid[c.geom]:
                        collision = dict(time=float(data.time),bodies=[m.body(m.geom_bodyid[g]).name for g in c.geom])
                        break
        mj.mj_forward(m,data)
        end = min(len(qref)-1,int((i+1)*fps/50))
        ref.qpos[pos] = qref[end]
        mj.mj_kinematics(m,ref)
        delta = (data.xpos[ids]-ref.xpos[ids])*1000
        err = data.qpos[pos[15:29]]-qref[end,15:29]
        tilt = np.degrees(np.arccos(np.clip(data.body('pelvis').xmat[8],-1.,1.)))
        drop = initial_z-data.qpos[2] if free else 0.
        records.append([float(data.time),*np.linalg.norm(delta,axis=1),tilt,drop*1000,abs(err).mean()*1000])
        if tilt>30. or drop>.25:
            failure = 'balance limit'
            break
    r = np.asarray(records)
    return dict(seconds=round(float(r[-1,0]),3),failure=failure,first_self_contact=collision,
                clipped_ticks=saturation,peak_tilt_deg=float(r[:,3].max()),peak_drop_mm=float(r[:,4].max()),
                wrist_median_mm=np.median(r[:,1:3],axis=0).tolist(),wrist_p95_mm=np.percentile(r[:,1:3],95,axis=0).tolist(),
                arm_mae_mrad=float(r[:,5].mean()),
                wrist_at_s={str(i):r[50*i-1,1:3].tolist() for i in (1,3,5,6,8) if len(r)>=50*i})


def pickup_trial(path,enc,dec,*,variant):
    """Fixed-base paired reference upper bound. Same commands for head and Dex3."""
    from coforobo.env.bare import BareStation
    from coforobo.policy.pickup_bc import park
    from coforobo.scene.grind import CycleError
    from experiments.student.grasp_eval import audit
    from experiments.student.physical import DriveCell

    if variant not in ('trace','replay','lower','legs'):
        raise ValueError('Unknown body controller')
    trace = variant!='replay'

    class BodyPD(DriveCell):
        def command(self,desired,speed):
            ctrl = super().command(desired,speed)
            if trace:
                # TRACE already outputs PD targets, not our compensated nominal goals.
                ctrl[controlled] = desired[controlled]
            return ctrl

    meta = Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/path.stem/'result.json'
    domain = BareStation.from_record(json.loads(meta.read_text())['domain'])
    m,bed = domain.build(fixed=True)
    drives.apply(m)
    goal = park(m)
    goal[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BodyPD(domain,m,bed,goal)
    c.trim = np.zeros(45)
    order = actuator_map(m)
    pos,vel = addresses(m)
    controlled = order<{'legs':12,'lower':15,'trace':29,'replay':0}[variant]
    with np.load(path) as a:
        recorded = a['desired'].astype(float)
        q = a['measured'].astype(float)
    planned = motion(q)
    dq = np.diff(planned,axis=0,append=planned[-1:])*50
    history = deque(maxlen=10)
    previous = np.zeros(29)
    body = np.zeros(45)
    failure = None
    limit = 6250
    for t in range(limit):
        if trace and t%20==0:
            idx = t//20+np.arange(10)*5
            token = enc(encoder_input(planned[idx],dq[idx],np.eye(3),'h2'))
            obs = decoder_input(token,history,c.data.qpos[pos],c.data.qvel[vel],np.zeros(3),
                                np.array([0.,0.,-1.]),previous)
            previous = np.clip(dec(obs).astype(float),-6.,6.)
            body[ORDER] = DEFAULT+SCALE*previous
        if t%10==0:
            start = c.prev.copy()
        dest = start+(recorded[t//10]-start)*((t%10+1)*.1)
        if trace:
            dest[controlled] = body[order[controlled]]
        target = c.prev+np.clip(dest-c.prev,-.0039,.0039)
        goal[c.pos] = target.clip(*m.actuator_ctrlrange.T)
        try:
            failure = c.step(goal)
        except CycleError as exc:
            failure = str(exc)
        if failure:
            break
    return dict(name=path.stem,variant=variant,
                **audit(c,failure,limit))


def motion(measured):
    # Interpolate 10 Hz measured positions at the decoder cadence.
    stamp = np.arange(len(measured))*5
    return np.stack([np.interp(np.arange(501),stamp,v) for v in measured.T],axis=1)


def physical(action):
    enc = network('model_encoder_full.onnx')
    dec = network('model_decoder.onnx')
    models = {k:make_robot(k=='fixed') for k in ('fixed','free')}
    posture = stand()
    results = []
    def trial(name,base,version,ref,fps,seconds,tokens=None):
        row = dict(name=name,base=base,version=version,
                   **follow(models[base],enc,dec,ref,fps,seconds=seconds,token_log=tokens))
        print(json.dumps(row),flush=True)
        results.append(row)
    if action=='stand':
        for base in models:
            trial('park',base,'native',np.tile(posture,(550,1)),50,10)
    elif action in ('tokens','arms'):
        for name,q,v10,v11,stationary in episodes():
            if not stationary:
                continue
            if action=='arms':
                # G1 finger targets can exceed our limits. Isolate the body decoder.
                q[:,31:] = posture[31:]
            for version,values in [('label10',v10),('label11',v11)]:
                trial(name,'fixed',version,q,30,8.5,values)
    elif action in ('coffee','pickup','lower','legs'):
        parts = json.loads(Path('experiments/student/split01.json').read_text())
        paths = sorted(Path('out/student05/complete').glob('*.npz'))[:3]
        if len(paths)!=3 or any(f.stem not in parts['train'] for f in paths):
            raise ValueError('Need three training motions')
        for path in paths:
            if action!='coffee':
                for variant in (('replay','trace') if action=='pickup' else (action,)):
                    row = pickup_trial(path,enc,dec,variant=variant)
                    print(row,flush=True)
                    results.append(row)
                continue
            with np.load(path) as a:
                if not (np.diff(a['ticks'])==100).all():
                    raise ValueError('Expected 10 Hz measured motion')
                q = motion(a['measured'].astype(float))
            for base in models:
                ref = q.copy()
                if base=='free':
                    ref[:,:12] = posture[:12]
                trial(path.stem,base,'native',ref,50,8.5)
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['labels','stand','tokens','arms','coffee','pickup','lower','legs'])
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = labels() if args.action=='labels' else physical(args.action)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
