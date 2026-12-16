"""Short, independent teacher replay windows. Not a student or task acceptance test."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.control.dex3 import Dex3Skin
from coforobo.control.proprio import SensorBus
from coforobo.env.bare import BareCell, BareStation
from coforobo.env.cap_station import CapStation
from coforobo.physics import SplitStep, backend, device_name
from coforobo.policy.pickup_bc import park
from coforobo.util import digest

WINDOWS = {'grasp':4000, 'lift':4600, 'carry':6500, 'switch':15600, 'fill':17200,
           'full':19050, 'tamper_carry':44800, 'press_onset':46400, 'press':48300}
LENGTH = 100
ROOT = Path('out/contact_rl/bare_01')
OUT = Path('out/mjlab/windows')


def source(case, radius_mm=0., thumb_only=False, capsules=False, middle=False, *, prefix_only=False):
    start, end = ROOT/f'turn{case}_official', ROOT/f'finish{case}y65'
    info = json.loads((start/'initial.json').read_text())
    link = json.loads((end/'source.json').read_text())
    if link['world']!=digest(start/'world.npz') or not info['teacher_ff']:
        raise ValueError('Expected matching official feed-forward source and continuation')
    with np.load(start/'world.npz') as a, np.load(end/'world.npz') as b:
        commands, poses, controls = [a[k] if prefix_only else np.concatenate((a[k],b[k]))
                                     for k in ('nominal','qpos','ctrl')]
    c,goal = build_source(info,radius_mm,thumb_only,capsules,middle)
    return c,goal,commands,poses,controls,info


def build_source(info,radius_mm,thumb_only,capsules, middle=False):
    cfg = station(info['domain'],radius_mm,thumb_only,capsules,middle)
    if cfg.pulse or cfg.coffee!='columns':
        raise ValueError('Fixture requires the archived unperturbed column material')
    model, bed = cfg.build()
    legacy = model.actuator_gainprm[:,0].copy(), -model.actuator_biasprm[:,2].copy()
    drives.apply(model)
    goal = park(model)
    goal[model.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg, model, bed, goal)
    c.physics = SplitStep('native')
    drives.sync_servo(model,c.controller.servo)
    c.controller.servo.enable_teacher_feedforward(*legacy)
    return c,goal


def continuous(case, radius_mm, thumb_only, capsules, preload_mm=0., middle=False, dose_only=False, balance_n=6.,
               slow_release=True,live_finish=False):
    c,goal,commands,_,_,_ = source(case,radius_mm,thumb_only,capsules,middle,prefix_only=live_finish)
    return run_feedback(c,goal,commands,case,radius_mm,thumb_only,capsules,preload_mm,middle,dose_only,
                        balance_n,slow_release,live_finish=live_finish)


def dose_metrics(c):
    """Offline judge diagnostics only. Never provide these fields to the controller."""
    dose = np.asarray(c.trace['dose'])
    ids = np.flatnonzero(dose>0.)
    if not len(ids):
        return None
    end = int(ids[-1])
    if dose[end]>=1.:
        end = int(np.flatnonzero(dose>=1.)[0])
    span = slice(int(ids[0]),end+1)
    target = c.data.site('dose_target').xpos
    xyz = np.asarray(c.trace['basket_xyz'])[span]
    dist = 1000*np.linalg.norm(xyz-target,axis=1)
    q = np.asarray(c.trace['qpos'])[span]
    j = int(c.model.joint('portafilter').qposadr[0])
    quat = q[:,j+3:j+7]
    cosine = 1.-2.*np.sum(quat[:,1:3]**2,axis=1)/np.sum(quat**2,axis=1)
    tilt = np.rad2deg(np.arccos(cosine.clip(-1.,1.)))
    fork = np.asarray(c.trace['fork_n'])[span]
    grip = np.asarray(c.trace['grip_n'])[span]
    return dict(first_tick=int(ids[0])+1,last_tick=end+1,final_fraction=float(dose[end]),
                last_fork_pads_n=np.asarray(c.trace['fork_pads_n'][end]).tolist(),
                min_fork_n=float(fork.min()),last_fork_n=float(fork[-1]),
                min_grip_n=grip.min(0).tolist(),last_grip_n=grip[-1].tolist(),
                max_distance_mm=float(dist.max()),last_distance_mm=float(dist[-1]),
                max_tilt_deg=float(tilt.max()),last_tilt_deg=float(tilt[-1]))


def run_feedback(c,goal,commands,case,radius_mm,thumb_only,capsules,preload_mm=0., middle=False,
                 dose_only=False, balance_n=6., slow_release=True, *, live_finish=False):
    from time import monotonic

    from coforobo.audit.bare_score import evaluate
    from coforobo.scene.grind import CycleError
    if live_finish and dose_only:
        raise ValueError('Live finish requires a full cycle')
    if preload_mm:
        from coforobo.control.seat_support import SeatSupport
        c.controller.seat_support = SeatSupport(preload_mm,balance_n,slow_release=slow_release)
    c.physics = SplitStep()
    started = monotonic()
    failure = None
    for t,command in enumerate(commands):
        goal[c.pos] = command
        try:
            failure = c.step(goal)
        except CycleError as exc:
            failure = str(exc)
        if failure or (dose_only and c.dose==1.):
            break
        if t%1000==0:
            print('continuous',t,round(monotonic()-started,2),flush=True)
    stages = {}
    if live_finish and not failure:
        # Privileged teacher only: the archived press commands were closed over
        # the native object poses and loads, not the current Warp trajectory.
        from coforobo.teacher.bare_finish_teacher import Continuation
        teacher = Continuation(c)
        stages = teacher.stages
        try:
            teacher.pickup(incline=teacher.last[21],yaw_end=65.)
            teacher.press()
            teacher.put_back()
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            failure = str(exc)
    rim = None
    if failure and 'tamper_base' in failure and 'rim' in failure:
        from coforobo.scripts.tamper_clearance import rim_report
        rim = rim_report(c.model,c.data)
    failed_contacts = contact_diagnostics(c) if failure=='Lost grasp or dropped tool' else []
    interfaces = station_diagnostics(c) if failure in (
        'Interrupted dose','Button overload','Button pressed without seated basket') else []
    fork_gaps = {c.model.geom(i).name:1e6*mj.mj_geomDistance(c.model,c.data,c.base_id,i,.1,None)
                 for i in sorted(c.rails)} if failure=='Interrupted dose' else {}
    # Keep the lead-up to a drop: the contact set on the final tick alone
    # cannot distinguish gradual unloading from a previous impact.
    tail = {k:np.asarray(c.trace[k][-10:]).tolist() for k in ('grip_n','base_n','fork_n','pad_n','basket_xyz')}
    tail['max_joint_speed'] = [float(abs(v[c.vel]).max()) for v in c.trace['qvel'][-10:]]
    return dict(case=case,radius_mm=radius_mm,thumb_only=thumb_only,capsules=capsules,engine=c.physics.name,
                failed_contacts=failed_contacts,fork_gaps_um=fork_gaps,physics=c.physics.provenance(),
                failure_tail=tail if failure else None,station_contacts=interfaces,rim=rim,
                live_finish=live_finish,finish_stages=stages,archive_commands=len(commands),
                dose_diagnostics=dose_metrics(c),preload_mm=preload_mm,middle=middle,balance_n=balance_n if preload_mm else None,
                scope='dose' if dose_only else 'cycle',dose_complete=bool(c.dose==1. and not c.coffee_fault),
                slow_release=slow_release if preload_mm else None,
                return_tick=c.return_tick,
                peak_preload_mm=1000*c.controller.seat_support.peak if preload_mm else 0.,
                seconds=monotonic()-started,
                ticks=len(c.controller.history) if live_finish else t+1,total=None if live_finish else len(commands),
                stop=failure,dose=c.dose,returned=bool(c.returned),
                report=evaluate(c,failure))


def record(case=2):
    folder = OUT if case==2 else OUT.with_name(f'windows_turn{case}')
    c,goal,commands,poses,controls,info = source(case)
    bed = c.powder
    folder.mkdir(exist_ok=True,parents=True)
    starts = {t:name for name,t in WINDOWS.items()}
    for t in range(max(starts)+LENGTH):
        if t in starts:
            name, starts_tick = starts[t], t
            snap: dict[str, Any] = dict(domain=json.dumps(info['domain']),tick=t,nominal=commands[t:t+LENGTH],
                        qpos=c.data.qpos.copy(),qvel=c.data.qvel.copy(),warm=c.data.qacc_warmstart.copy(),
                        time=c.data.time,prev=c.prev.copy(),dose=c.dose,fill_steps=c.fill_steps,
                        pressed_steps=c.pressed_steps,stable=c.stable,picked=c.picked,returned=c.returned,
                        h=bed.h.copy(),depth=bed.depth.copy(),fill=bed.fill,lost=bed.lost,bound=bed.bound,
                        last=bed.last.copy(),vel=bed.vel.copy())
            rows = {k:[] for k in ('ctrl','ff','touch','next_q','grip','tamp','dose_trace','payload','compression')}
        goal[c.pos] = commands[t]
        if failure:=c.step(goal):
            raise RuntimeError(f'{t}: {failure}')
        if not np.allclose(controls[t],c.data.ctrl,rtol=0,atol=1e-10):
            raise ValueError(f'Native control differs from archive at {t}')
        if t>=min(starts) and t-starts_tick<LENGTH:
            np.testing.assert_allclose(c.data.qpos,poses[t+1],rtol=0,atol=1e-9)
            append(rows,c)
            if t==starts_tick+LENGTH-1:
                np.savez(folder/(name+'.npz'),**snap,**rows)
                print('verified',name,t+1,flush=True)
        if t%5000==0:
            print('native',t,flush=True)


def append(rows,c):
    for k,v in dict(ctrl=c.data.ctrl,ff=c.data.qfrc_applied[c.vel],touch=c.bus.last_touch,next_q=c.data.qpos,
                    grip=c.trace['grip_n'][-1],tamp=c.trace['tamp_n'][-1],dose_trace=c.dose,
                    payload=c.model.body('basket').mass.item()-c.mass0,compression=c.powder.depth).items():
        rows[k].append(np.array(v,copy=True))


class RecordedCell(BareCell):
    """Apply captured motor controls and the actual feed-forward, not a new policy."""
    applied: np.ndarray

    def _init_feedback(self,model):
        self.bus = SensorBus(model)
        self.skin = Dex3Skin(model)
        self.controller = SimpleNamespace(tau_ff=np.zeros(model.nu))

    def command(self,desired,speed):
        return self.applied


def station_diagnostics(c):
    """Inspect terminal support/button contacts, never re-integrate the state."""
    m,d = c.model,c.data
    output = []
    for first,second in [('fork','basket_base'),('fork_b','basket_base'),('finger_pad','cap')]:
        a,b = m.geom(first).id,m.geom(second).id
        contacts = []
        for i,point in enumerate(d.contact):
            if set(point.geom)!={a,b}:
                continue
            force = np.zeros(6)
            if point.efc_address>=0:
                mj.mj_contactForce(m,d,i,force)
            normal = point.frame[:3]*(1 if point.geom[0]==a else -1)
            contacts.append(dict(normal=normal.tolist(),distance_um=float(point.dist*1e6),
                                 active=bool(point.efc_address>=0),load_n=float(force[0])))
        output.append(dict(pair=[first,second],contacts=contacts,
                           native_distance_um=1e6*mj.mj_geomDistance(m,d,a,b,.1,None)))
    return output


def contact_diagnostics(c):
    """Independent narrowphase on the actual pre-integration Warp transforms."""
    m,d = c.model,c.data
    handles = [i for i,name in enumerate(c.names) if name=='handle' and m.geom_contype[i]]
    rows = []
    for body,slot in c.digits.items():
        fingers = np.flatnonzero((m.geom_bodyid==body) & (m.geom_contype!=0))
        candidates = [(float(mj.mj_geomDistance(m,d,int(f),h,.01,None)),int(f),h)
                      for f in fingers for h in handles
                      if m.geom_contype[f]&m.geom_conaffinity[h] or m.geom_contype[h]&m.geom_conaffinity[f]]
        if not candidates:
            continue
        distance,f,h = min(candidates)
        reported = [i for i in range(d.ncon) if set(d.contact[i].geom)=={f,h}]
        rows.append(dict(digit=m.body(body).name, force_n=float(c.trace['grip_n'][-1][slot]),
                         finger=m.geom(f).name, handle=m.geom(h).name, native_distance_um=distance*1e6,
                         contacts=len(reported),active=sum(int(d.contact[i].efc_address>=0) for i in reported)))
    return rows


def station(domain, radius_mm, thumb_only, capsules, middle=False):
    if not radius_mm:
        return BareStation.from_record(domain)
    digits = ('thumb_2',) if thumb_only else ('thumb_2','index_1')
    if middle:
        digits += ('middle_1',)
    return replace(CapStation.from_record(domain),radius_mm=radius_mm,digits=digits,capsules=capsules)


class _ArchiveProbe42(SplitStep):
    """Use 4.2 only for the isolated replay of already verified 4.1 inputs."""
    def _create_simulation(self,m):
        from coforobo.physics import simulation
        return simulation(m,1,deterministic=self.deterministic,archive_probe_42=True)


def replay(snap, engine, radius_mm=0., thumb_only=False, capsules=False, middle=False, *, observe=None,
           archive_probe_42=False):
    cfg = station(json.loads(str(snap['domain'])),radius_mm,thumb_only,capsules,middle)
    m,bed = cfg.build()
    drives.apply(m)
    goal = snap['qpos'].copy()
    c = RecordedCell(cfg,m,bed,goal)
    c.physics = _ArchiveProbe42(engine) if archive_probe_42 else SplitStep(engine)
    c.data.qpos[:] = goal
    c.data.qvel[:] = snap['qvel']
    c.data.qacc_warmstart[:] = snap['warm']
    c.data.time = float(snap['time'])
    c.prev = snap['prev'].copy()
    for key in ('dose','fill_steps','pressed_steps','stable','picked','returned'):
        setattr(c,key,snap[key].item())
    for key in ('fill','lost','bound'):
        setattr(bed,key,snap[key].item())
    for key in ('h','depth','last','vel'):
        setattr(bed,key,snap[key].copy())
    bed.update_heights()
    c.compression = bed.depth
    c.payload()
    rows = {k:[] for k in ('ctrl','ff','touch','next_q','grip','tamp','dose_trace','payload','compression')}
    failure = None
    basket = m.body('basket')
    for command,ctrl,ff in zip(snap['nominal'],snap['ctrl'],snap['ff'],strict=True):
        expected_mass = np.float32(basket.mass.item())
        goal[c.pos] = command
        c.applied = ctrl
        c.controller.tau_ff = ff
        failure = c.step(goal)
        if c.physics.sim is not None:
            # Payload changes at the end of every tenth tick. Check what the
            # solver actually consumed, not just the host-side dose counter.
            used_mass = c.physics.sim.wp_model.body_mass.numpy()[0,basket.id]
            if used_mass != expected_mass:
                raise RuntimeError(f'Stale body mass: {used_mass} != {expected_mass}')
        append(rows,c)
        if observe is not None:
            observe(c)
        if failure:
            break
    return {k:np.stack(v) for k,v in rows.items()},failure,contact_diagnostics(c) if failure else []


def compare_window(snap, radius_mm=0., thumb_only=False, capsules=False, middle=False, *, archive_probe_42=False):
    if archive_probe_42:
        if radius_mm or mj.__version__!='4.2.0':
            raise ValueError('The 4.2 probe requires stock geometry and a separate 4.2 runtime')
        # Do not silently substitute a new native trajectory for the archived ground truth.
        ref = snap
    else:
        ref, failure, _ = replay(snap,'native')
        if failure:
            raise ValueError(f'Native restore failed: {failure}')
        for k,v in ref.items():
            np.testing.assert_allclose(v,snap[k],rtol=0,atol=1e-8,err_msg=k)
    candidate = None
    if radius_mm:
        archive = ref
        ref, issue, _ = replay(snap,'native',radius_mm,thumb_only,capsules,middle)
        n_ref = len(ref['ctrl'])
        candidate = dict(radius_mm=radius_mm,thumb_only=thumb_only,capsules=capsules,middle=middle,native_failure=issue,native_steps=n_ref,
                         grip_mae_n=float(np.abs(ref['grip']-archive['grip'][:n_ref]).mean()),
                         basket_mm=float(np.linalg.norm(ref['next_q'][:,53:56]-archive['next_q'][:n_ref,53:56],axis=1).max()*1000))
        if issue:
            return dict(start=int(snap['tick']),steps=0,passed=False,failure='native: '+issue,candidate=candidate)
    actual, failure, contacts = replay(snap,'mjlab',radius_mm,thumb_only,capsules,middle,
                                        archive_probe_42=archive_probe_42)
    n = len(actual['ctrl'])
    for k in ('ctrl','ff'):
        # The device stores float32; require identical commands at device precision.
        np.testing.assert_array_equal(actual[k],ref[k][:n].astype(np.float32))
    def error(key):
        return np.abs(actual[key]-ref[key][:n])
    def summary(row):
        return dict(grasp_ms=int((row['grip'][:n].min(1)>.5).sum()),
                    final_grip_n=row['grip'][n-1].tolist(),
                    dose_end=float(row['dose_trace'][n-1]), payload_end_g=float(row['payload'][n-1]*1000),
                    peak_press_n=float(row['tamp'][:n].max()),
                    max_compression_mm=float(row['compression'][:n].max()*1000),
                    touch_peak_n=float(row['touch'][:n].max()))
    delta = error('next_q')
    return dict(start=int(snap['tick']),steps=n,failure=failure,failed_contacts=contacts,candidate=candidate,
                physics=SplitStep('mjlab').provenance(),reference='archive-4.1' if archive_probe_42 else 'native',
                passed=bool(n==LENGTH and failure is None),
                payload_start_g=float(snap['payload'][0]*1000),
                native=summary(ref),warp=summary(actual),
                basket_mm=float(np.linalg.norm(delta[:,53:56],axis=1).max()*1000),
                tamper_mm=float(np.linalg.norm(delta[:,60:63],axis=1).max()*1000),
                joint_mrad=float(delta[:,7:52].max()*1000),
                grip_mae_n=float(error('grip').mean()),touch_mae_n=float(error('touch').mean()),
                touch_max_n=float(error('touch').max()),press_mae_n=float(error('tamp').mean()),
                compression_mm=float(error('compression').max()*1000),
                payload_mg=float(error('payload').max()*1e6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--record',action='store_true')
    mode.add_argument('--continuous',action='store_true')
    mode.add_argument('--archive-probe-42',action='store_true',help='Use 4.2 with original archived 4.1 targets')
    parser.add_argument('--case',type=int,choices=(2,3),default=2)
    parser.add_argument('--pad-radius',type=float,default=0.)
    parser.add_argument('--dose-only',action='store_true',help='Stop at first full dose, not a cycle acceptance test')
    parser.add_argument('--live-finish',action='store_true',help='Replan the privileged teacher after landing')
    parser.add_argument('--preload-mm',type=float,default=0.)
    parser.add_argument('--fast-release',action='store_true',help='Use the initial symmetric filter for comparison')
    parser.add_argument('--balance-n',type=float,default=6.,help='Middle minus index load target, 4 to 6 N')
    parser.add_argument('--middle',action='store_true')
    parser.add_argument('--thumb-only',action='store_true')
    parser.add_argument('--capsules',action='store_true')
    parser.add_argument('--phases',nargs='+',choices=WINDOWS,default=list(WINDOWS))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.archive_probe_42 and (args.output is None or args.pad_radius):
        parser.error('4.2 comparison requires --output and original meshes')
    if args.fast_release and not args.preload_mm:
        parser.error('--fast-release requires --preload-mm')
    if args.balance_n!=6. and (not args.preload_mm or not 4.<=args.balance_n<=6.):
        parser.error('Specify --preload-mm and a balance setpoint in [4, 6] N')
    if args.live_finish and (not args.continuous or args.dose_only):
        parser.error('--live-finish requires --continuous without --dose-only')
    if args.dose_only and not args.continuous:
        parser.error('--dose-only requires --continuous')
    if args.preload_mm and (not args.continuous or not 0<args.preload_mm<=.6):
        parser.error('Wrist preload requires --continuous and a bound in (0, 0.6] mm')
    if args.middle and (not args.pad_radius or args.thumb_only):
        parser.error('--middle requires pads on both thumb and index')
    if (args.capsules or args.thumb_only) and not args.pad_radius:
        parser.error('Specify --pad-radius for an experimental pad shape')
    if args.record:
        if args.pad_radius:
            parser.error('Recording is restricted to the unmodified reference scene')
        record(args.case)
        return
    folder = OUT if args.case==2 else OUT.with_name(f'windows_turn{args.case}')
    if args.output is None:
        suffix = f'_cap{args.pad_radius:g}' if args.pad_radius else ''
        if args.capsules:
            suffix += '_capsules'
        if args.thumb_only:
            suffix += '_thumb'
        if args.middle:
            suffix += '_middle'
        if args.preload_mm:
            suffix += f'_preload{args.preload_mm:g}_balance{args.balance_n:g}'
            if args.fast_release:
                suffix += '_fast'
        if args.case!=2:
            suffix += f'_turn{args.case}'
        device = 'cpu' if args.continuous and backend()=='native' else device_name().replace(':','')
        args.output = OUT.parent/f'windows41_{device}{suffix}.json'
    if args.continuous:
        prefix = 'live_' if args.live_finish else ('dose_' if args.dose_only else 'continuous_')
        path = args.output.with_name(prefix+backend()+'_'+args.output.name)
        report = continuous(args.case,args.pad_radius,args.thumb_only,args.capsules,args.preload_mm,
                            args.middle,args.dose_only,args.balance_n,not args.fast_release,args.live_finish)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(report,indent=2,allow_nan=False))
        print(report,flush=True)
        passed = report['dose_complete'] and not report['stop'] if args.dose_only else report['report']['physical']
        if not passed:
            raise SystemExit(1)
        return
    report = {}
    for name in args.phases:
        with np.load(folder/(name+'.npz')) as file:
            report[name] = compare_window(dict(file),args.pad_radius,args.thumb_only,args.capsules,args.middle,
                                          archive_probe_42=args.archive_probe_42)
        print(name,report[name],flush=True)
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
