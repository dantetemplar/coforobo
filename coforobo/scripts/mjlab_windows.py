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


def source(case, radius_mm=0., thumb_only=False, capsules=False):
    start, end = ROOT/f'turn{case}_official', ROOT/f'finish{case}y65'
    info = json.loads((start/'initial.json').read_text())
    link = json.loads((end/'source.json').read_text())
    if link['world']!=digest(start/'world.npz') or not info['teacher_ff']:
        raise ValueError('Expected matching official feed-forward source and continuation')
    with np.load(start/'world.npz') as a, np.load(end/'world.npz') as b:
        commands, poses, controls = [np.concatenate((a[k],b[k])) for k in ('nominal','qpos','ctrl')]
    c,goal = build_source(info,radius_mm,thumb_only,capsules)
    return c,goal,commands,poses,controls,info


def build_source(info,radius_mm,thumb_only,capsules):
    cfg = station(info['domain'],radius_mm,thumb_only,capsules)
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


def continuous(case, radius_mm, thumb_only, capsules):
    c,goal,commands,_,_,_ = source(case,radius_mm,thumb_only,capsules)
    return run_feedback(c,goal,commands,case,radius_mm,thumb_only,capsules)


def run_feedback(c,goal,commands,case,radius_mm,thumb_only,capsules):
    from time import monotonic

    from coforobo.audit.bare_score import evaluate
    from coforobo.scene.grind import CycleError
    c.physics = SplitStep()
    started = monotonic()
    failure = None
    for t,command in enumerate(commands):
        goal[c.pos] = command
        try:
            failure = c.step(goal)
        except CycleError as exc:
            failure = str(exc)
        if failure:
            break
        if t%1000==0:
            print('continuous',t,round(monotonic()-started,2),flush=True)
    failed_contacts = contact_diagnostics(c) if failure=='Lost grasp or dropped tool' else []
    return dict(case=case,radius_mm=radius_mm,thumb_only=thumb_only,capsules=capsules,engine=c.physics.name,
                failed_contacts=failed_contacts,physics=c.physics.provenance(),
                seconds=monotonic()-started,
                ticks=t+1,total=len(commands),stop=failure,dose=c.dose,returned=bool(c.returned),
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


def station(domain, radius_mm, thumb_only, capsules):
    if not radius_mm:
        return BareStation.from_record(domain)
    digits = ('thumb_2',) if thumb_only else ('thumb_2','index_1')
    return replace(CapStation.from_record(domain),radius_mm=radius_mm,digits=digits,capsules=capsules)


def replay(snap, engine, radius_mm=0., thumb_only=False, capsules=False):
    cfg = station(json.loads(str(snap['domain'])),radius_mm,thumb_only,capsules)
    m,bed = cfg.build()
    drives.apply(m)
    goal = snap['qpos'].copy()
    c = RecordedCell(cfg,m,bed,goal)
    c.physics = SplitStep(engine)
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
        if failure:
            break
    return {k:np.stack(v) for k,v in rows.items()},failure,contact_diagnostics(c) if failure else []


def compare_window(snap, radius_mm=0., thumb_only=False, capsules=False):
    # Reject a bad restore before attributing any differences to the new engine.
    ref, failure, _ = replay(snap,'native')
    if failure:
        raise ValueError(f'Native restore failed: {failure}')
    for k,v in ref.items():
        np.testing.assert_allclose(v,snap[k],rtol=0,atol=1e-8,err_msg=k)
    candidate = None
    if radius_mm:
        archive = ref
        ref, issue, _ = replay(snap,'native',radius_mm,thumb_only,capsules)
        n_ref = len(ref['ctrl'])
        candidate = dict(radius_mm=radius_mm,thumb_only=thumb_only,capsules=capsules,native_failure=issue,native_steps=n_ref,
                         grip_mae_n=float(np.abs(ref['grip']-archive['grip'][:n_ref]).mean()),
                         basket_mm=float(np.linalg.norm(ref['next_q'][:,53:56]-archive['next_q'][:n_ref,53:56],axis=1).max()*1000))
        if issue:
            return dict(start=int(snap['tick']),steps=0,passed=False,failure='native: '+issue,candidate=candidate)
    actual, failure, contacts = replay(snap,'mjlab',radius_mm,thumb_only,capsules)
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
    parser.add_argument('--case',type=int,choices=(2,3),default=2)
    parser.add_argument('--pad-radius',type=float,default=0.)
    parser.add_argument('--thumb-only',action='store_true')
    parser.add_argument('--capsules',action='store_true')
    parser.add_argument('--phases',nargs='+',choices=WINDOWS,default=list(WINDOWS))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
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
        if args.case!=2:
            suffix += f'_turn{args.case}'
        device = 'cpu' if args.continuous and backend()=='native' else device_name().replace(':','')
        args.output = OUT.parent/f'windows41_{device}{suffix}.json'
    if args.continuous:
        path = args.output.with_name('continuous_'+backend()+'_'+args.output.name)
        report = continuous(args.case,args.pad_radius,args.thumb_only,args.capsules)
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(report,indent=2,allow_nan=False))
        print(report,flush=True)
        if not report['report']['physical']:
            raise SystemExit(1)
        return
    report = {}
    for name in args.phases:
        with np.load(folder/(name+'.npz')) as file:
            report[name] = compare_window(dict(file),args.pad_radius,args.thumb_only,args.capsules)
        print(name,report[name],flush=True)
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
