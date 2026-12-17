"""Streaming diverse bare-cell teacher trajectories in tmux-friendly batches.

Workers reuse a calibrated prefix per seed, branch over 2 landing variants and
2 finish variants using exact Checkpoint snapshots, and save only full physical
cycles that pass bare_score and the landing checks. Progress is written to
<out>/state.json and <out>/run_log.jsonl so a tmux runner can be resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from coforobo.audit.bare_score import evaluate as score
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.env.press_cell import Station
from coforobo.physics import simulation_pool
from coforobo.policy.pickup_bc import park
from coforobo.scene.grind import CycleError
from coforobo.teacher.bare_finish_teacher import Continuation
from coforobo.teacher.bare_landing import filter_turn, plan
from coforobo.teacher.branch import RunState, _capture, _restore
from coforobo.teacher.core import distribute
from coforobo.util import save
from experiments.probes.bare_dataset import build_labels, clean


def _setup(seed: int, prefix_params: dict[str, Any]):
    cfg = BareStation.draw(seed)
    pose = prefix_params.get("pose")
    if pose is not None:
        cfg = replace(cfg, pose=tuple(float(v) for v in pose))
    label_cfg = Station.draw(seed)
    if pose is not None:
        label_cfg = replace(label_cfg, pose=tuple(float(v) for v in pose))
    knots = build_labels(label_cfg, prefix_params)
    model, bed = cfg.build()
    kp = model.actuator_gainprm[:, 0].copy()
    kd = -model.actuator_biasprm[:, 2].copy()
    drives.apply(model)
    initial = park(model)
    initial[model.joint("head_pitch_joint").qposadr.item()] = .82
    cell = BareCell(cfg, model, bed, initial)
    drives.sync_servo(model, cell.controller.servo)
    cell.controller.servo.enable_teacher_feedforward(kp, kd)
    if prefix_params.get('seat_support_mm'):
        from coforobo.control.seat_support import SeatSupport
        cell.controller.seat_support = SeatSupport(prefix_params['seat_support_mm'],6.)
    return RunState(model,cell), cfg, knots, initial


def _step(cell: BareCell, goal: np.ndarray, command: np.ndarray) -> None:
    goal[cell.pos] = command
    problem = cell.step(goal)
    if problem or cell.coffee_fault:
        raise CycleError(str(problem or cell.coffee_fault))


def _last(model: mj.MjModel, cell: BareCell) -> np.ndarray:
    q = model.qpos0.copy()
    q[cell.pos] = cell.prev
    return q


def _episode_metrics(cell: BareCell, diagnosis: dict[str, Any]) -> dict[str, Any]:
    q = np.asarray(cell.trace["qpos"])
    fields = np.asarray(cell.fields)
    rot = Rotation.from_quat(q[:, [57, 58, 59, 56]])
    tilt = np.degrees(np.arccos(rot.as_matrix()[:, 2, 2].clip(-1., 1.)))
    carried = np.flatnonzero(q[:,62]-q[0,62]>.090)
    turn = int(carried[0])+100 if len(carried) else len(q)-1
    support = np.array(cell.trace['base_n'])[max(0,turn-499):turn+1]
    return dict(
        lift_support_min_N=float(support.min()),lift_support_mean_N=float(support.mean()),
        lift_support_low_ms=int((support<=.5).sum()),lift_support_zero_ms=int((support==0.).sum()),
        physical=bool(diagnosis.get("physical")),
        samples=len(q),
        peak_N=float(diagnosis.get("peak_N", 0.)),
        palm_share=float(diagnosis.get("palm_share", 0.)),
        base_min_N=float(diagnosis.get("base_min_N", 0.)),
        max_offset_mm=float(diagnosis.get("max_offset_mm", 0.)),
        grip_gaps_ms=int(diagnosis.get("grip_gaps_ms", 0)),
        max_lift_mm=float((q[:, 55] - cell.floor_z).max() * 1000.),
        tilt_end_deg=float(tilt[-1]),
        yaw_deg=float(45. + rot[-1].as_euler("ZYX", degrees=True)[0]),
        drift_mm=float(np.linalg.norm(q[-500:, 53:56] - q[-1, 53:56], axis=1).max() * 1000.),
        spread_before_mm=float(fields[cell.return_tick // 100].std() * 1000.) if cell.return_tick else float("nan"),
        spread_after_mm=float(fields[-1].std() * 1000.),
        spill=float(cell.powder.lost),
        bottom_min_last500_N=float(np.asarray(cell.trace["base_n"])[-500:].min()),
        handle_max_N=float(np.asarray(cell.trace["handle_mat_n"])[cell.return_tick or 0:].max()),
        min_digit_N=float(np.asarray(cell.trace["grip_n"]).min()),
    )


def _save_episode(dest: Path, cell: BareCell, cfg: BareStation, params: dict[str, Any],
                  branch: dict[str, Any], diagnosis: dict[str, Any], metrics: dict[str, Any],
                  *, prepared: bool=False) -> dict[str, Any]:
    n = len(cell.trace["ctrl"])
    capture: Any = cell.controller.capture if prepared else cell.controller.history
    if len(capture)!=n:
        raise RuntimeError(f'History mismatch {len(capture)} != {n}')
    dest.mkdir(parents=True, exist_ok=False)
    world: dict[str, Any] = {k: np.asarray(v[:n]) for k, v in cell.trace.items()}
    fields = np.asarray(cell.fields)
    surface = cell.powder.surface()
    if not prepared:
        nominal = np.stack([h[6] for h in cell.controller.history],axis=0)
        if nominal.shape!=(n,cell.model.nu):
            raise RuntimeError(f'Bad nominal shape {nominal.shape}')
        with (dest / "world.npz").open("xb") as f:
            np.savez_compressed(
                f, **world, nominal=nominal, unscored_nominal=np.zeros((0, cell.model.nu), dtype=float),
                end_qpos=cell.data.qpos, end_qvel=cell.data.qvel,
                fields=fields, spill=cell.powder.lost, final_surface=surface, **cell.powder.particle_log(),
            )
        cell.controller.save(dest / "packets.npz")
    tags = list(branch.get("tags", []))
    if metrics["tilt_end_deg"] > 1.5 or metrics["drift_mm"] > .15 or metrics["max_offset_mm"] > .38 or metrics["base_min_N"] < 1.5:
        tags.append("borderline_metrics")
    if branch.get("turn_error_mm") and np.linalg.norm(branch["turn_error_mm"]) > 1e-9:
        tags.append("recovery")
    info = dict(
        scope="bare-oracle-dataset",
        generator="scripted-privileged-teacher-branched",
        tool=VERSION,
        seed=int(params["seed"]),
        domain=clean(asdict(cfg)),
        mujoco=mj.__version__, physics=cell.physics.provenance(),
        drives="unitree_rl_lab/teacher_ff",
        privileged="oracle-pose-1",
        failure=None,
        samples=n,
        params=clean(params),
        branch=clean(branch),
        tags=tags,
        score=clean(diagnosis),
        metrics=clean(metrics),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    if prepared:
        from experiments.probes.coffee300 import prepare
        prepare(dest,info,world,fields,cell.powder.particle_log(),capture,cell.model)
    save(dest / "initial.json", info)
    save(dest / "result.json", clean({**info, "diagnosis": diagnosis}))
    save(dest / "meta.json", clean({"params": params, "branch": branch, "tags": tags, "metrics": metrics,
                                    "diagnosis": diagnosis}))
    return info


def run_cluster(task: dict[str, Any], lane=None) -> dict[str, Any]:
    seed = int(task["seed"])
    out_dir = Path(task["out_dir"])
    started = time.time()
    try:
        run, cfg, knots, initial = _setup(seed, task["prefix"])
        if lane is not None:
            run.cell.physics = lane
        if task.get('prepared'):
            from collections import defaultdict

            from experiments.probes.coffee300 import PacketTape, TraceColumn
            run.cell.controller.capture = PacketTape()
            if len(task['landings'])==1 and len(task['landings'][0]['finishes'])==1:
                # Avoid copying unused reserved capacity in branched teachers.
                run.cell.trace = defaultdict(TraceColumn)
        model = run.model
        cell = run.cell
        lo, hi = model.actuator_ctrlrange.T
        goal = initial.copy()
        path = CubicSpline(np.arange(2820) * 10., knots)(np.arange(28200).clip(max=28190)).clip(lo, hi)
        for _ in range(cfg.rgb_lag_ms):
            _step(cell, goal, initial[cell.pos])
        for cmd in path:
            _step(cell, goal, cmd)
        if not cell.return_tick or cell.dose != 1.:
            return dict(status="prefix_failed", seed=seed, reason="Missing loaded return", seconds=round(time.time() - started, 1))
        prefix_tick = len(cell.trace["ctrl"])
        snap_prefix = _capture(run) if len(task['landings'])>1 else None
        results = []
        for li, land_spec in enumerate(task["landings"]):
            if li:
                assert snap_prefix is not None
                _restore(run, snap_prefix)
            cell = run.cell
            model = run.model
            landing_failure = None
            stages = {"prefix": prefix_tick}
            try:
                def drive(name: str, commands: np.ndarray) -> None:
                    stages[name] = len(cell.trace["ctrl"])
                    for q in commands:
                        if not np.isfinite(q).all() or (q[cell.pos] < lo - 1e-7).any() or (q[cell.pos] > hi + 1e-7).any():
                            raise ValueError("Outside actuator limits: " + name)
                        _step(cell, q, q[cell.pos])
                radius = float(land_spec.get("radius_mm", 1.65))
                drive("distribution", distribute(model, _last(model, cell), radius, float(land_spec.get("direction", 1.0))))
                x_mm = float(land_spec.get("land_x_mm", 415.0))
                y_mm = float(land_spec.get("land_y_mm", 50.0))
                yaw = float(land_spec.get("land_yaw_deg", -10.0))
                lean = float(land_spec.get("lean", .115))
                sink = float(land_spec.get("sink_mm", .25))
                sigma = float(land_spec.get("sigma", 32.0))
                err = np.asarray(land_spec.get("turn_error_mm", [0., 0.]), float)
                for name, z, count, ms in [("turn", 1.19, 64, 2450), ("lower", 1.075, 46, 1850),
                                           ("land", cell.level_z - .001 * sink, 22, 1250)]:
                    target = np.array([(x_mm + (err[0] if name == "turn" else 0.)) * .001,
                                       (y_mm + (err[1] if name == "turn" else 0.)) * .001, z])
                    poses = plan(model, _last(model, cell), cell.data.qpos.copy(), target, yaw, lean, count, ms)
                    if name == "turn" and sigma:
                        poses = filter_turn(poses, sigma)
                    drive(name, poses)
                    if name == "lower":
                        drive("settle", np.tile(_last(model, cell), (350, 1)))
                drive("hold", np.tile(_last(model, cell), (800, 1)))
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                landing_failure = str(exc)
            if landing_failure is not None:
                results.append(dict(status="landing_failed", seed=seed, landing=li, reason=landing_failure,
                                    params=clean(land_spec), seconds=round(time.time() - started, 1)))
                continue
            landing_tick = len(cell.trace["ctrl"])
            finishes = land_spec["finishes"]
            snap_land = _capture(run) if len(finishes) > 1 else None
            for fi, finish_spec in enumerate(finishes):
                if fi:
                    assert snap_land is not None
                    _restore(run, snap_land)
                    cell = run.cell
                    model = run.model
                finish_failure = None
                try:
                    teacher = Continuation(cell)
                    teacher.pickup(incline=teacher.last[21], yaw_end=float(finish_spec.get("yaw_end", 65.0)))
                    teacher.press(limit=float(finish_spec.get("press_limit", 55.0)),
                                  plateau=float(finish_spec.get("plateau", 45.0)))
                    teacher.put_back()
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    finish_failure = str(exc)
                n = len(cell.trace["ctrl"])
                diagnosis = score(cell, finish_failure)
                metrics = _episode_metrics(cell, diagnosis)
                landing_ok = bool(
                    np.isfinite(metrics["spread_before_mm"])
                    and metrics["tilt_end_deg"] <= 3.0
                    and metrics["drift_mm"] <= .25
                    and metrics["bottom_min_last500_N"] > .5
                    and metrics["handle_max_N"] <= 1e-9
                    and -15.0 < metrics["yaw_deg"] < -5.0
                    and metrics["spread_after_mm"] < metrics["spread_before_mm"]
                    and metrics["spill"] <= .02
                    and metrics["grip_gaps_ms"] == 0
                )
                ok = bool(diagnosis.get("physical")) and finish_failure is None and landing_ok
                branch = dict(
                    landing=li, finish=fi, land_params=clean(land_spec),
                    finish_params=clean(finish_spec),
                    turn_error_mm=clean(land_spec.get("turn_error_mm", [0., 0.])),
                    tags=clean(list(land_spec.get("tags", [])) + list(finish_spec.get("tags", []))),
                    stages={**stages, "landing_tick": landing_tick, "finish_tick": n},
                )
                common = dict(task["prefix"])
                common.update({k: v for k, v in land_spec.items() if k not in ("finishes", "tags")})
                common.update(finish_spec)
                if not ok:
                    results.append(dict(status="failed", seed=seed, landing=li, finish=fi,
                                        reason=diagnosis.get("failure") or finish_failure or "landing check",
                                        landing_ok=landing_ok, metrics=metrics, params=clean(common),
                                        seconds=round(time.time() - started, 1)))
                else:
                    name = f"ep{int(task['cid']):04d}_s{seed}_l{li}_f{fi}"
                    dest = out_dir / name
                    info = _save_episode(dest,cell,cfg,common,branch,diagnosis,metrics,
                                         prepared=task.get('prepared',False))
                    results.append(dict(status="ok", seed=seed, landing=li, finish=fi,
                                        dest=str(dest), metrics=metrics, tags=info["tags"],
                                        params=clean(common), seconds=round(time.time() - started, 1)))
        return dict(status="cluster_done", seed=seed, cid=task["cid"], results=results,
                    seconds=round(time.time() - started, 1))
    except CycleError as exc:
        return dict(status='prefix_failed',seed=seed,cid=task['cid'],reason=str(exc),
                    seconds=round(time.time()-started,1))
    except Exception as exc:
        return dict(status="cluster_error", seed=seed, cid=task.get("cid"), error=repr(exc),
                    seconds=round(time.time() - started, 1))


def run_clusters(tasks,*,teacher_io=False):
    """One controller per seed; one shared Warp solver per compatible group."""
    from coforobo.batched_step import run_lockstep
    return [dict(result,worlds_by_tick=widths,ticks=sum(widths.values()))
            for result,widths in run_lockstep(run_cluster,tasks,teacher_io=teacher_io)]


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return run_cluster(task)


def make_cluster(cid: int, seed_start: int, out_dir: Path) -> dict[str, Any]:
    seed = seed_start + cid
    rng = np.random.default_rng([seed, 4519])
    prefix: dict[str, Any] = {"seed": seed, "category": "cluster"}
    # Mild calibrated prefix variation; keep the known-good zone dominant.
    if rng.random() < 0.30:
        prefix.update(
            relief_mm=round(float(rng.uniform(1.24, 1.36)), 3),
            carry_yaw=round(float(rng.uniform(1.90, 2.10)), 3),
            incline=round(float(rng.uniform(9.10, 9.26)), 3),
            raise_mm=round(float(rng.uniform(4.00, 4.10)), 3),
        )
        prefix["tags"] = ["prefix_variation"]
    if rng.random() < 0.04:
        prefix["grasp_candidate"] = int(rng.choice([3, 5, 8, 10, 15, 18]))
        prefix.setdefault("tags", []).append("grasp_candidate")

    def safe_land(is_borderline: bool = False, recovery: bool = False) -> dict[str, Any]:
        p: dict[str, Any]
        if is_borderline:
            p = dict(
                radius_mm=round(float(rng.uniform(1.2, 2.05)), 3),
                direction=float(rng.choice([-1., 1.])),
                land_x_mm=round(float(rng.uniform(400., 432.)), 2),
                land_y_mm=round(float(rng.uniform(32., 68.)), 2),
                land_yaw_deg=round(float(rng.uniform(-14.2, -5.8)), 3),
                lean=round(float(rng.uniform(.08, .155)), 4),
                sink_mm=round(float(rng.uniform(.05, .55)), 3),
                sigma=round(float(rng.uniform(2., 55.)), 2),
            )
            p["tags"] = ["borderline_landing"]
        else:
            p = dict(
                radius_mm=round(float(rng.uniform(1.50, 1.82)), 3),
                direction=float(rng.choice([-1., 1.])),
                land_x_mm=round(float(rng.uniform(410., 424.)), 2),
                land_y_mm=round(float(rng.uniform(43., 58.)), 2),
                land_yaw_deg=round(float(rng.uniform(-11.8, -8.2)), 3),
                lean=round(float(rng.uniform(.116, .135)), 4),
                sink_mm=round(float(rng.uniform(.22, .40)), 3),
                sigma=round(float(rng.uniform(20., 40.)), 2),
            )
            p["tags"] = ["safe_landing"]
        if recovery:
            angle = float(rng.uniform(0., 2. * np.pi))
            mag = float(rng.uniform(.8, 3.0))
            p["turn_error_mm"] = [round(mag * np.cos(angle), 3), round(mag * np.sin(angle), 3)]
            p["tags"].append("recovery")
        return p

    def safe_finish(borderline: bool = False) -> dict[str, Any]:
        if borderline:
            return dict(yaw_end=round(float(rng.uniform(61.5, 65.5)), 3),
                        press_limit=round(float(rng.uniform(55.5, 60.)), 3),
                        plateau=round(float(rng.uniform(39.5, 46.)), 3), tags=["borderline_finish"])
        return dict(yaw_end=round(float(rng.uniform(56., 63.5)), 3),
                    press_limit=round(float(rng.uniform(52., 58.5)), 3),
                    plateau=round(float(rng.uniform(41., 45.)), 3), tags=["safe_finish"])

    # Two landing variants, two finish variants each; occasional borderline/recovery branch.
    landings = []
    landings.append(safe_land(recovery=(rng.random() < 0.12)))
    if rng.random() < 0.20:
        landings.append(safe_land(is_borderline=True))
    else:
        landings.append(safe_land())
    for i, land in enumerate(landings):
        land["finishes"] = [safe_finish(borderline=(rng.random() < 0.12)), safe_finish(borderline=False)]
    return dict(cid=cid, seed=seed, prefix=prefix, landings=landings, out_dir=str(out_dir))


def _scan_ok(out_dir: Path) -> int:
    ep = out_dir / "episodes"
    if not ep.exists():
        return 0
    return sum(1 for p in ep.glob("*/result.json") if json.loads(p.read_text()).get("diagnosis", {}).get("physical"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed-start", type=int, default=17920000)
    ap.add_argument("--start-cid", type=int, default=0)
    ap.add_argument("--max-clusters", type=int, default=500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ep_dir = args.out / "episodes"
    ep_dir.mkdir(exist_ok=True)
    log = args.out / "run_log.jsonl"
    state_path = args.out / "state.json"
    ok = _scan_ok(args.out)
    next_cid = args.start_cid
    if state_path.exists():
        st = json.loads(state_path.read_text())
        ok = max(ok, int(st.get("ok", 0)))
        next_cid = max(next_cid, int(st.get("next_cid", 0)))
    attempts = 0
    pending: dict[Any, dict[str, Any]] = {}
    with simulation_pool(args.workers) as pool:
        while ok < args.target and next_cid < args.max_clusters:
            while len(pending) < args.workers and next_cid < args.max_clusters:
                task = make_cluster(next_cid, args.seed_start, ep_dir)
                pending[pool.submit(_worker, task)] = task
                next_cid += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                task = pending.pop(fut)
                try:
                    result: dict[str, Any] = fut.result()
                except Exception as exc:
                    result = dict(status="crash", cid=task["cid"], seed=task["seed"], error=repr(exc))
                attempts += 1
                result_items = result.get("results", [result])
                new_ok = sum(1 for r in result_items if r.get("status") == "ok")
                ok += new_ok
                row = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), cid=task["cid"], seed=task["seed"],
                           status=result.get("status"), new_ok=new_ok, total_ok=ok,
                           details=[{k: v for k, v in r.items() if k in ("status", "reason", "error", "seed", "landing", "finish", "tags")} for r in result_items])
                with log.open("a") as f:
                    f.write(json.dumps(clean(row), ensure_ascii=False) + "\n")
                tmp = state_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(clean(dict(total_ok=ok, target=args.target, next_cid=next_cid,
                                                     attempts=attempts, workers=args.workers, updated=row["time"])),
                                           indent=2, ensure_ascii=False))
                tmp.replace(state_path)
                print(json.dumps(clean(row), ensure_ascii=False)[:600], flush=True)
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(dict(total_ok=ok, target=args.target, next_cid=next_cid,
                                         attempts=attempts, workers=args.workers,
                                         complete=ok >= args.target, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))),
                               indent=2, ensure_ascii=False))
    tmp.replace(state_path)
    print(f"DONE ok={ok} target={args.target} next_cid={next_cid}", flush=True)


if __name__ == "__main__":
    main()
