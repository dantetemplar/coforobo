"""Offline physical optimisation of the teacher's fork approach for bare labels.

Restore unmodified state of a *training* roll-in and vary just wrist height
via joint goals. Score on real reactions and digit loads. No probe, teacher,
timing or per-scene parameter is used in deployed control.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from coforobo.env.bare import BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.teacher.bare_labels import Chain, smooth
from coforobo.util import digest, load, save

START,STOP = 10600,13400
PROBES = (0.,.25,.5,.75,1.,1.25,1.5,1.75,2.,0.)
KEYS = ('qpos','qvel','ctrl','grip_n','fork_n','fork_pads_n','base_n','handle_mat_n')


def shifted(chain,goals,mm):
    if not 0.<=mm<=2.:
        raise ValueError('Out of training range')
    if not mm:
        return goals.copy()
    result = goals.copy()
    t = np.arange(1060,2051)
    q = result[t,17:24].astype(float)
    p,r,_ = chain.fk(q)
    p[:,2] += mm*.001*smooth((t-1060)/90)*smooth((2050-t)/65)
    value,err,angle = chain.solve(q,p,r)
    if max(err.max(),angle.max())>.001:
        raise ValueError('Inaccurate training solution')
    result[t,17:24] = value
    return result


def probe(root,folder,dest):
    info = load(folder/'initial.json')
    cfg = BareStation.from_record(info['domain'])
    index = info['index']
    source = root/f'shard{index//128}/examples.npz'
    target = folder.parent/f'tilt1/shard{index//128}/labels.npz'
    if (info['scope']!='bare-kinematic-training' or info['autonomous'] or not 0<=index<512 or
            info['source']!=digest(source) or info['labels']!=digest(target) or cfg.seed>=10**9):
        raise ValueError('Expected training data')
    with np.load(source) as a,np.load(target) as b:
        knots = a['goals'][index%128].astype(float)
        knots[:,17:24] = b['left'][index%128]
    with np.load(folder/'world.npz') as data:
        ref = {k:data[k] for k in (*KEYS,'nominal')}
    dest.mkdir(exist_ok=False)
    model,bed = cfg.build()
    initial = park(model)
    initial[model.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg,model,bed,initial)
    chain = Chain(model)
    goal = initial.copy()
    for value in ref['nominal'][:START]:
        goal[c.pos] = value
        if error:=c.step(goal):
            raise ValueError(error)
    for k in KEYS:
        np.testing.assert_array_equal(c.trace[k],ref[k][:START])
    if not c.picked or c.dose or c.trace['fork_n'][-1]:
        raise ValueError('Expected empty airborne grasp')
    for stream in c.trace.values():
        stream.clear()
    c.controller.history.clear()
    c.fields.clear()
    c.powder.particle_frames.clear()
    results = []
    lo,hi = model.actuator_ctrlrange.T
    for j,mm in enumerate(PROBES):
        trial = clone(c)
        new = shifted(chain,knots,mm)
        path = CubicSpline(np.arange(len(new))*10.,new)(np.arange(START,STOP)-cfg.rgb_lag_ms).clip(lo,hi)
        # Preserve the exact common nominal before the perturbation, including
        # negligible tails from the offline cubic interpolator.
        prefix = cfg.rgb_lag_ms+1
        path[:prefix] = ref['nominal'][START:START+prefix]
        if abs(np.diff(path,axis=0)).max()>.004:
            raise ValueError('Discontinuous probe')
        failure = None
        for command in path:
            goal[trial.pos] = command
            failure = trial.step(goal)
            if failure:
                break
        w = {k:np.asarray(trial.trace[k]) for k in KEYS}
        n = len(w['ctrl'])
        if not mm:
            if failure!=load(folder/'training.json')['failure']:
                raise ValueError('Different control failure')
            for k in KEYS:
                np.testing.assert_array_equal(w[k],ref[k][START:])
        with (dest/f'{j}.npz').open('xb') as f:
            np.savez_compressed(f,allow_pickle=False,**w,nominal=path[:n])
        fork = w['fork_n']
        row = dict(mm=mm,samples=n,failure=failure,peak_N=float(fork.max()),
                   min_final_N=float(fork[-500:].min()),min_digit_N=float(w['grip_n'].min()),
                   dual_ms=int((w['fork_pads_n'].min(1)>.05).sum()),
                   stable=bool(not failure and n==STOP-START and (fork[-500:]>.25).all() and
                               (w['grip_n']>.5).all()))
        print(row,flush=True)
        results.append(row)
    if results[0]!=results[-1]:
        raise ValueError('Nonrepeatable diagnostics')
    save(dest/'results.json',dict(autonomous=False,scope='teacher fork calibration only',
                                  source=digest(folder/'world.npz'),seed=cfg.seed,results=results))


def clone(cell):
    import copy

    import mujoco as mj
    memo = {}
    for item in (cell, cell.controller.state):
        model = item.model
        data = mj.MjData(model)
        mj.mj_copyData(data, model, item.data)
        memo[id(model)] = model
        memo[id(item.data)] = data
    result = copy.deepcopy(cell, memo)
    fusion = result.controller.fusion
    fusion.read = lambda: fusion.packet.touch
    result.payload()
    return result
