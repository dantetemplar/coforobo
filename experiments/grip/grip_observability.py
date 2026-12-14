"""Offline probe: how much sub-mm registration error survives raw hand telemetry?

World geometry is for diagnostic targets and score only. Does not export a
policy or feed object poses into the learner. All repeated seeds stay grouped.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

from experiments.common.cell_teacher import save
from experiments.common.policy import OUT
from experiments.common.proprio import actuator_map


def read(p):
    return json.loads(p.read_text())


def sample(folder,robot,stride=10):
    if (folder/'labels.npz').exists():
        data = folder/'labels.npz'
        world = data
        seed = read(folder/'source.json')['seed']
        begin = 0
    else:
        data = folder/'packets.npz'
        world = folder/'world.npz'
        seed = read(folder/'initial.json')['domain']['seed']
        begin = 42000
    if seed>=1000000000:
        raise ValueError('Reserved evaluation')
    with np.load(world) as w:
        q = w['qpos'][begin:]
        if not len(q):
            return None
        physical = w['tool_forces'][begin:,2,2]
    actual = [Rotation.from_quat(q[:,[i+4,i+5,i+6,i+3]]) for i in (53,60)]
    rel = 1000*actual[0].inv().apply(q[:,60:63]-q[:,53:56])
    use = (rel[:,2]<16.) & (rel[:,2]>-16.) & (np.linalg.norm(rel[:,:2],axis=1)<4.)
    ids = np.flatnonzero(use)[::stride]
    if len(ids)<5:
        return None
    with np.load(data) as w:
        kinematics = w['q'][begin:]
        telemetry = np.concatenate((kinematics[:,31:].reshape(-1,2,7),w['tau'][begin:,31:].reshape(-1,2,7),
                                    w['touch'][begin:]),axis=2)
    # No absolute base state: relative transforms cancel it. Compare in exactly
    # the same basis as the measurements. Delays remain those of the sensor bus.
    d = mj.MjData(robot)
    order = actuator_map(robot)
    address = robot.jnt_qposadr[robot.actuator_trnid[:,0]]
    if not np.allclose(q[ids][:,address],kinematics[ids][:,order],atol=1.e-9,rtol=0):
        raise ValueError('Joint mapping')
    origins, rotations = [], []
    for i in ids:
        d.qpos[address] = kinematics[i,order]
        mj.mj_kinematics(robot,d)
        wrists = [d.body(s+'_hand_mount') for s in ('left','right')]
        origins.append([h.xpos.copy() for h in wrists])
        rotations.append([h.xmat.reshape(3,3).copy() for h in wrists])
    origins = np.asarray(origins)*1000
    rotations = np.asarray(rotations)
    root = Rotation.from_quat(q[ids][:,[4,5,6,3]]).inv()
    targets = []
    for j,k in enumerate((53,60)):
        f = Rotation.from_matrix(rotations[:,j]).inv()
        origin = 1000*(root.apply(q[ids,k:k+3]-q[ids,:3])+robot.qpos0[:3])
        point = f.apply(origin-origins[:,j])
        normal = f.apply(root.apply(actual[j][ids].apply([0.,0.,1.])))
        targets.append(np.c_[point,normal])
    # Filter strictly backwards, with no reset between nearby frames.
    values = []
    for gain in (1.,.04,.005):
        smooth = lfilter([gain],[1.,gain-1],telemetry,axis=0,zi=(1.-gain)*telemetry[:1])
        values.append(smooth[0][ids])
    return dict(name=folder.name,seed=seed,ids=ids+begin,x=np.stack(values,axis=2),y=np.stack(targets,axis=1),
                wrist=origins,frames=rotations,rel=rel[ids],contact=physical[ids]>.5,
                basis=(root*actual[0][ids]).inv().as_matrix())


def fit(rows,kind,penalty):
    x = np.concatenate([r['x'] for r in rows])
    y = np.concatenate([r['y'] for r in rows])
    modes = {'motors':slice(0,14),'skin':slice(14,None),'fused':slice(None)}
    groups = ((0,7),(7,14),(14,21),(21,33))
    if kind=='fixed':
        return lambda r: np.broadcast_to(y.mean(axis=0),r['y'].shape)
    params = []
    for hand in range(2):
        def extract(v, index=hand):
            if kind in modes:
                return v[:,index,:,modes[kind]].reshape(len(v),-1)
            touch = v[:,index,:,14:]
            totals = np.stack([touch[:,:,lo:hi].sum(2) for lo,hi in groups],axis=2)
            if kind=='sums':
                return totals.reshape(len(v),-1)
            if kind!='shape':
                raise ValueError(kind)
            ratios = np.concatenate([touch[:,:,lo:hi]/(.25+totals[:,:,j,None])
                                     for j,(lo,hi) in enumerate(groups)],axis=2)
            return np.concatenate([totals,ratios],axis=2).reshape(len(v),-1)
        z = extract(x)
        avg = z.mean(0)
        if kind in modes:
            floor = np.tile(np.repeat([.0002,.02,.1],[7,7,33])[modes[kind]],3)
        elif kind=='sums':
            floor = .1
        else:
            floor = np.tile(np.repeat([.1,.005],[4,33]),3)
        scale = np.maximum(z.std(0),floor)
        features = (z-avg)/scale
        center = y[:,hand].mean(0)
        weight = np.linalg.solve(features.T@features+penalty*np.eye(len(scale)),features.T@(y[:,hand]-center))
        params.append((extract,avg,scale,weight,center))

    def estimate(row):
        return np.stack([((fn(row['x'])-mu)/sd).clip(-5.,5.) @ w+b for fn,mu,sd,w,b in params],axis=1)
    return estimate


def errors(row,pred):
    # Project residuals into the true basket frame ONLY for offline scoring.
    err = np.einsum('nhij,nhj->nhi',row['frames'],pred[:,:,:3]-row['y'][:,:,:3])
    diff = np.einsum('nij,nj->ni',row['basis'],err[:,1]-err[:,0])
    rot = np.einsum('nhij,nhj->nhi',row['frames'],pred[:,:,3:]-row['y'][:,:,3:])
    return dict(xy_mm=np.linalg.norm(diff[:,:2],axis=1),z_mm=abs(diff[:,2]),
                normal_deg=np.degrees(np.linalg.norm(rot[:,1]-rot[:,0],axis=1)),
                left_mm=np.linalg.norm(err[:,0],axis=1),right_mm=np.linalg.norm(err[:,1],axis=1))


def summary(metrics):
    return {k:np.percentile(v,[50,95,100]).tolist() for k,v in metrics.items()}


def probe(root,dest,*,second=False):
    model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    rows = []
    patterns = ('stroke?','vstroke?','tstroke?','together?')
    for pattern in patterns+(('tuned?',) if second else ()):
        for path in sorted(root.glob(pattern)):
            if not path.is_dir():
                continue
            item = sample(path,model)
            if item is not None:
                rows.append(item)
    train = [r for r in rows if r['seed'] in range(17291100,17291104)]
    if second:
        test = [r for r in rows if r['seed'] in range(17294400,17294404)]
        rows = [r for r in rows if r['seed'] not in range(17291104,17291108)]
    else:
        test = [r for r in rows if r['seed'] in range(17291104,17291108)]
    if not test or not train or len(rows)!=len(train)+len(test):
        raise ValueError('Unexpected groups')
    report = dict(train=[r['name'] for r in train],test=[r['name'] for r in test],results={})
    for kind in ('fixed','motors','sums','skin','shape','fused'):
        estimator = fit(train,kind,10.)
        group = {}
        for r in test:
            err = errors(r,estimator(r))
            group[r['name']] = dict(samples=len(r['ids']),contact_count=int(r['contact'].sum()),stats=summary(err))
            print(kind,r['name'],len(r['ids']),np.round(group[r['name']]['stats']['xy_mm'],3),flush=True)
        report['results'][kind] = group
    save(dest,report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--second',action='store_true')
    probe(**vars(p.parse_args()))
