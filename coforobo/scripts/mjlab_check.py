"""Compare a batch of H2 station replays with the native reference on the same host."""
from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from time import perf_counter

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.env.bare import BareCell, BareStation
from coforobo.physics import SplitStep, Worlds, device_name
from coforobo.policy.pickup_bc import park


def render_check(worlds: Worlds) -> dict:
    """Render on the same buffers as the physics step, not a second model."""
    from importlib import import_module
    mw = import_module('mujoco_warp')
    wp = worlds.wp
    sim = worlds.sim
    m,d = sim.wp_model,sim.wp_data
    with wp.ScopedDevice(sim.wp_device):
        wp.synchronize_device()
        rc = mw.create_render_context(sim.mj_model,nworld=sim.num_envs,cam_res=(256,192),
                                      cam_active=['head_left'],render_rgb=True,render_depth=True,render_seg=False)
        def frame():
            mw.kinematics(m,d)
            mw.com_pos(m,d)
            mw.camlight(m,d)
            mw.refit_bvh(m,d,rc)
            mw.render(m,d,rc)
            wp.synchronize_device()
        frame()
        before = rc.depth_data.numpy().copy()
        rgb = rc.rgb_data.numpy().copy()
        # Move only one camera through its actual joint between physics samples.
        joint = int(sim.mj_model.joint('head_pitch_joint').qposadr.item())
        initial = worlds.qpos[0,joint].clone()
        worlds.qpos[0,joint] -= .1
        wp.synchronize_device()
        frame()
        after = rc.depth_data.numpy().copy()
        worlds.qpos[0,joint] = initial
        wp.synchronize_device()
        frame()
        if not (np.isfinite(before).all() and np.median(before)>0 and np.ptp(rgb[0])>0):
            raise ValueError('Invalid camera buffers')
        start = perf_counter()
        for _ in range(8):
            frame()
        ms = 1000*(perf_counter()-start)/(8*sim.num_envs)
        return dict(width=256,height=192,ms_per_frame=ms,median_depth_m=float(np.median(before)),
                    changed_fraction=float(np.mean(np.abs(after[0]-before[0])>.001)),
                    other_worlds_unchanged=bool(np.array_equal(before[1:],after[1:])),
                    restored=bool(np.array_equal(before,rc.depth_data.numpy())))


def compare(count: int, ticks: int, device: str, *, fixed: bool = True, render: bool = False) -> dict:
    if not 1 <= ticks <= 1000 or not 1 <= count <= 256:
        raise ValueError('Expected 1..256 worlds and 1..1000 ticks')
    m, bed = BareStation.draw(17950000).build(fixed=fixed)
    drives.apply(m)
    bed.apply(m,0.)
    joints = m.actuator_trnid[:,0]
    pos, vel = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
    q = park(m)
    q[m.joint('head_pitch_joint').qposadr.item()] = .82
    data = mj.MjData(m)
    data.qpos[pos] = q[pos]
    state = np.tile(np.r_[0.,data.qpos,data.qvel], (count,1))
    ctrl = np.empty((count,ticks,m.nu))
    expected = np.empty((ticks,m.nq))
    sensors = np.empty((ticks,m.nsensordata))
    native = SplitStep('native')
    for i in range(ticks):
        native.begin(m,data)
        data.ctrl[:] = (q[pos]+data.qfrc_bias[vel]/m.actuator_gainprm[:,0]).clip(*m.actuator_ctrlrange.T)
        ctrl[:,i] = data.ctrl
        native.finish(m,data)
        expected[i] = data.qpos
        sensors[i] = data.sensordata
    start = perf_counter()
    worlds = Worlds(m,count,device)
    worlds.rollout(state,ctrl[:,:1])
    ready = perf_counter()
    result, packets = worlds.rollout(state,ctrl)
    elapsed = perf_counter()-ready
    basket = m.joint('portafilter').qposadr.item()
    delta = np.abs(result[:,:,1:1+m.nq]-expected)
    error = np.abs(packets-sensors).max(axis=(0,1))
    per_sensor = {m.sensor(i).name:float(error[a:a+d].max())
                  for i,(a,d) in enumerate(zip(m.sensor_adr,m.sensor_dim,strict=True)) if error[a:a+d].max()>.01}
    return dict(device=device, fixed=fixed, worlds=count, ticks=ticks, mujoco=mj.__version__,
                renderer=render_check(worlds) if render else None,
                mjlab=version('mjlab'), mujoco_warp=version('mujoco-warp'), warp=version('warp-lang'),
                cuda_graph=worlds.sim.use_cuda_graph, startup_s=ready-start, seconds=elapsed,
                world_steps_per_second=count*ticks/elapsed,
                max_joint_rad=float(delta[:,:,pos].max()),
                max_basket_mm=float(delta[:,:,basket:basket+3].max()*1000),
                sensor_max_abs=float(error.max()), sensor_differences=per_sensor,
                deterministic=int(getattr(worlds.sim.wp_model.opt,'deterministic',0)),
                replica_qpos_max=float(np.abs(result[:,:,1:1+m.nq]-result[:1,:,1:1+m.nq]).max()),
                replica_qvel_max=float(np.abs(result[:,:,1+m.nq:]-result[:1,:,1+m.nq:]).max()),
                replica_max_abs=float(np.max(np.abs(result-result[:1]))))


def balance(name: str, seed: int = 17823006) -> dict:
    """Reproduce the existing free-balance test without concealing intermittent losses."""
    cfg = BareStation.draw(seed)
    m, bed = cfg.build()
    initial = park(m)
    cell = BareCell(cfg,m,bed,initial)
    cell.physics = SplitStep(name)
    for _ in range(250):
        failure = cell.step(initial)
        if failure:
            raise RuntimeError(failure)
    handle = np.asarray(cell.trace['handle_mat_n'][-50:])
    support = np.asarray(cell.trace['mat_n'][-50:])
    base = np.asarray(cell.trace['base_n'][-50:])
    return dict(seed=seed, handle_min_n=float(handle.min()), handle_mean_n=float(handle.mean()),
                missing_ticks=(np.flatnonzero(handle<=0)+201).tolist(), base_min_n=float(base.min()),
                support_mean_n=float(support.mean()), expected_n=.38*9.81,
                passed=bool(handle.min()>.2 and base.min()>3. and abs(support.mean()-.38*9.81)<=.01
                            and not cell.picked and not np.any(cell.trace['grip_n'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worlds',type=int,default=2)
    parser.add_argument('--ticks',type=int,default=100)
    parser.add_argument('--device',default=device_name())
    parser.add_argument('--floating',action='store_true')
    parser.add_argument('--balance',action='store_true',help='Also compare floating contact stability')
    args = parser.parse_args()
    result = compare(args.worlds,args.ticks,args.device,fixed=not args.floating)
    if args.balance:
        import os
        os.environ['COFOROBO_DEVICE'] = args.device
        result['balance'] = {name:balance(name) for name in ('native','mjlab')}
    print(json.dumps(result,indent=2,allow_nan=False))
    if args.balance and not all(row['passed'] for row in result['balance'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
