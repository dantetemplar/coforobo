"""Generate diverse successful bare-cell full-cycle trajectories with privileged oracle labels.

Each trajectory is a real 1 kHz BareCell rollout with the same physics, contacts,
powder material model and independent bare_score physical judge as MCP episodes.
The generator is a scripted privileged teacher, not a learned policy: it uses
precomputed calibrated IK labels and exact simulator state. It intentionally
varies seeds/poses, finger grasp profiles, fork-approach relief, landing targets,
leaning/smoothing, landing perturbations and tamping parameters; only episodes
with diagnosis.physical == True and failure is None are kept in the main dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from scipy.interpolate import CubicSpline

from coforobo.audit.bare_score import evaluate as score
from coforobo.control.arms import Arms
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.env.press_cell import Station
from coforobo.physics import simulation_pool
from coforobo.policy.pickup_bc import park
from coforobo.scene.tool_geometry import load as load_profiles
from coforobo.teacher.bare_finish_teacher import Continuation
from coforobo.teacher.bare_labels import Chain, clearance, relabel
from coforobo.teacher.bare_landing import filter_turn, plan
from coforobo.teacher.bare_seating import shifted
from coforobo.teacher.core import PROFILES, distribute
from coforobo.teacher.tamp_teacher import grind_paths
from coforobo.util import save


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _profiles() -> list[np.ndarray]:
    path = Path("out/contact_rl/profiles_01/selected/left/policy.npz")
    with np.load(path) as data:
        action = data["action"].astype(float)
        candidates = data["candidates"].astype(float)
    rows = [action]
    for row in candidates:
        if not any(np.allclose(row, prior, atol=1e-9) for prior in rows):
            rows.append(row)
    return rows


def build_labels(cfg_label: BareStation | Station, params: dict[str, Any]) -> np.ndarray:
    cfg = cfg_label
    model, _ = cfg.build()
    grip = load_profiles(PROFILES)
    grip = dict(grip)
    rows = _profiles()
    candidate = int(params.get("grasp_candidate", 0))
    if not 0 <= candidate < len(rows):
        raise ValueError(f"grasp_candidate must be 0..{len(rows)-1}")
    grip["left"] = rows[candidate].copy()
    chunks = []
    for name, block in grind_paths(model, grip["left"]):
        chunks.append(block)
        if name == "withdraw":
            break
    full = np.concatenate(chunks, axis=0)
    pos = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    goals = full[::10][:, pos].astype(float)
    arms = Arms().model
    chain = Chain(arms)
    left, mm, deg = relabel(
        chain, goals[None],
        incline=float(params.get("incline", 9.18)),
        yaw=float(params.get("carry_yaw", 2.0)),
        raise_mm=float(params.get("raise_mm", 4.05)),
    )
    right_chain = Chain(arms, "right")
    right, err, angle = clearance(
        right_chain, goals[None],
        side=float(params.get("clearance_side", 9.0)),
        down=float(params.get("clearance_down", 5.0)),
    )
    if max(mm.max(), deg.max(), err.max(), angle.max()) > .05:
        raise ValueError("Label IK error too large")
    knots = goals.copy()
    knots[:, 17:24] = left[0]
    knots[:, 31:38] = right[0]
    knots = shifted(chain, knots, float(params.get("relief_mm", 1.3)))
    return knots


def _step(cell: BareCell, goal: np.ndarray, nominal: list[np.ndarray], error: Exception | None) -> str | None:
    nominal.append(goal[cell.pos].copy())
    problem = cell.step(goal)
    if problem:
        raise RuntimeError(problem)
    return None


def generate_one(dest: Path, params: dict[str, Any]) -> dict[str, Any]:
    """Run one complete candidate. Save trajectory only when physical is True."""
    started = time.time()
    seed = int(params["seed"])
    dest = Path(dest)
    if dest.exists():
        return dict(status="exists", seed=seed, dest=str(dest))
    try:
        cfg = BareStation.draw(seed)
        pose = params.get("pose")
        if pose is not None:
            pose = [float(v) for v in pose]
            if len(pose) != 5:
                raise ValueError("pose must be [x_m, y_m, yaw_deg, station_dx_m, station_dy_m]")
            cfg = replace(cfg, pose=tuple(pose))
        label_cfg = Station.draw(seed)
        if pose is not None:
            label_cfg = replace(label_cfg, pose=tuple(pose))
        knots = build_labels(label_cfg, params)

        model, bed = cfg.build()
        legacy_kp = model.actuator_gainprm[:, 0].copy()
        legacy_kd = -model.actuator_biasprm[:, 2].copy()
        drives.apply(model)
        initial = park(model)
        initial[model.joint("head_pitch_joint").qposadr.item()] = .82
        cell = BareCell(cfg, model, bed, initial)
        drives.sync_servo(model, cell.controller.servo)
        cell.controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
        lo, hi = model.actuator_ctrlrange.T
        goal = initial.copy()
        nominal: list[np.ndarray] = []
        meta: dict[str, Any] = dict(
            params=clean(params), pose=list(cfg.pose), stages={}, perturbed=bool(
                np.linalg.norm(np.asarray(params.get("turn_error_mm", [0., 0.]), float)) > 1e-9),
        )

        # 1. Calibrated pickup / lift / fork / grind / return prefix.
        path = CubicSpline(np.arange(2820) * 10., knots)(np.arange(28200).clip(max=28190)).clip(lo, hi)
        for _ in range(cfg.rgb_lag_ms):
            _step(cell, goal, nominal, None)
        for cmd in path:
            goal[cell.pos] = cmd
            _step(cell, goal, nominal, None)
        meta["stages"]["prefix"] = len(cell.trace["ctrl"])
        if not cell.return_tick or cell.dose != 1.:
            raise RuntimeError("Missing loaded return after prefix")

        start = len(cell.trace["ctrl"])
        start_anchor = start

        def last() -> np.ndarray:
            q = model.qpos0.copy()
            q[cell.pos] = cell.prev
            return q

        def drive(name: str, commands: np.ndarray) -> None:
            meta["stages"][name] = len(cell.trace["ctrl"]) - start_anchor
            for q in commands:
                if not np.isfinite(q).all() or (q[cell.pos] < lo - 1e-7).any() or (q[cell.pos] > hi + 1e-7).any():
                    raise ValueError("Outside actuator limits: " + name)
                _step(cell, q, nominal, None)

        # 2. Distribution, coordinated turn/lean, descent and supported landing.
        radius = float(params.get("radius_mm", 1.65))
        direction = float(params.get("direction", 1.0))
        if radius < 0:
            raise ValueError("radius_mm must be >= 0")
        drive("distribution", distribute(model, last(), radius, direction))
        x_mm = float(params.get("land_x_mm", 415.0))
        y_mm = float(params.get("land_y_mm", 50.0))
        yaw_deg = float(params.get("land_yaw_deg", -10.0))
        lean = float(params.get("lean", .115))
        sink_mm = float(params.get("sink_mm", .25))
        sigma = float(params.get("sigma", 32.0))
        if not .05 <= lean <= .18 or not 0. <= sink_mm <= .6 or not 0. <= sigma <= 60.:
            raise ValueError("Landing parameters outside validated bounds")
        turn_error = np.asarray(params.get("turn_error_mm", [0.0, 0.0]), float)
        if turn_error.shape != (2,) or np.linalg.norm(turn_error) > 20.:
            raise ValueError("turn_error_mm must be [dx,dy] with norm <= 20 mm")
        for name, z, count, ms in [("turn", 1.19, 64, 2450), ("lower", 1.075, 46, 1850),
                                   ("land", cell.level_z - .001 * sink_mm, 22, 1250)]:
            target = np.array([(x_mm + (turn_error[0] if name == "turn" else 0.)) * .001,
                               (y_mm + (turn_error[1] if name == "turn" else 0.)) * .001, z])
            poses = plan(model, last(), cell.data.qpos.copy(), target, yaw_deg, lean, count, ms)
            if name == "turn" and sigma:
                poses = filter_turn(poses, sigma)
            drive(name, poses)
            if name == "lower":
                drive("settle", np.tile(last(), (350, 1)))
        drive("hold", np.tile(last(), (800, 1)))
        meta["stages"]["landed"] = len(cell.trace["ctrl"]) - start_anchor

        # 3. Privileged right-hand tamper pickup, supported press and return.
        original_step = cell.step

        def recorded_step(goal_inner: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            nominal.append(goal_inner[cell.pos].copy())
            return original_step(goal_inner, *args, **kwargs)

        cell.step = recorded_step  # type: ignore[method-assign]
        teacher = Continuation(cell)
        finish_failure = None
        try:
            teacher.pickup(incline=teacher.last[21], yaw_end=float(params.get("yaw_end", 65.0)))
            teacher.press(limit=float(params.get("press_limit", 55.0)),
                          plateau=float(params.get("plateau", 45.0)))
            teacher.put_back()
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            finish_failure = str(exc)
        n = len(cell.trace["ctrl"])
        meta["stages"]["finish"] = n - start_anchor
        diagnosis = score(cell, finish_failure)
        info = dict(
            scope="bare-oracle-dataset",
            generator="scripted-privileged-teacher",
            tool=VERSION,
            seed=seed,
            domain=clean(asdict(cfg)),
            mujoco=mj.__version__, physics=cell.physics.provenance(),
            drives="unitree_rl_lab/teacher_ff",
            privileged="oracle-pose-1",
            failure=finish_failure,
            samples=n,
            params=clean(params),
            score=diagnosis,
            stages=meta["stages"],
            generated_seconds=round(time.time() - started, 2),
        )
        from scipy.spatial.transform import Rotation
        q = np.asarray(cell.trace["qpos"])
        fields = np.asarray(cell.fields)
        rot = Rotation.from_quat(q[:, [57, 58, 59, 56]])
        tilt = np.degrees(np.arccos(rot.as_matrix()[:, 2, 2].clip(-1., 1.)))
        metrics = dict(
            physical=bool(diagnosis.get("physical")),
            samples=n,
            peak_N=float(diagnosis.get("peak_N", 0.)),
            palm_share=float(diagnosis.get("palm_share", 0.)),
            base_min_N=float(diagnosis.get("base_min_N", 0.)),
            max_offset_mm=float(diagnosis.get("max_offset_mm", 0.)),
            grip_gaps_ms=int(diagnosis.get("grip_gaps_ms", 0)),
            max_lift_mm=float((q[:, 55] - cell.floor_z).max() * 1000.),
            tilt_end_deg=float(tilt[-1]),
            yaw_deg=float((45. + rot[-1].as_euler("ZYX", degrees=True)[0])),
            drift_mm=float(np.linalg.norm(q[-500:, 53:56] - q[-1, 53:56], axis=1).max() * 1000.),
            spread_before_mm=float(fields[cell.return_tick // 100].std() * 1000.) if cell.return_tick else float("nan"),
            spread_after_mm=float(fields[-1].std() * 1000.),
            spill=float(cell.powder.lost),
            bottom_min_last500_N=float(np.asarray(cell.trace["base_n"])[-500:].min()),
            handle_max_N=float(np.asarray(cell.trace["handle_mat_n"])[cell.return_tick or 0:].max()),
            min_digit_N=float(np.asarray(cell.trace["grip_n"]).min()),
            generator_seconds=round(time.time() - started, 2),
        )
        landing_ok = bool(
            metrics["tilt_end_deg"] <= 3.0
            and metrics["drift_mm"] <= .25
            and metrics["bottom_min_last500_N"] > .5
            and metrics["handle_max_N"] <= 1e-9
            and -15.0 < metrics["yaw_deg"] < -5.0
            and metrics["spread_after_mm"] < metrics["spread_before_mm"] if np.isfinite(metrics["spread_before_mm"]) else False
            and metrics["spill"] <= .02
            and metrics["grip_gaps_ms"] == 0
        )
        info["metrics"] = metrics
        result = {**info, "diagnosis": diagnosis}
        ok = bool(diagnosis.get("physical")) and finish_failure is None and landing_ok
        if not ok:
            # Keep compact failure evidence for sampling diagnostics, not a dataset episode.
            dest.mkdir(parents=True, exist_ok=True)
            save(dest / "failed.json", clean(result))
            return dict(status="failed", seed=seed, dest=str(dest),
                        failure=diagnosis.get("failure") or finish_failure or "landing check",
                        landing_ok=landing_ok, metrics=metrics, params=clean(params),
                        seconds=round(time.time() - started, 2))
        world = {k: np.asarray(v[:n]) for k, v in cell.trace.items()}
        surface = cell.powder.surface()
        dest.mkdir(parents=True, exist_ok=False)
        with (dest / "world.npz").open("xb") as f:
            np.savez_compressed(
                f, **world,
                nominal=np.asarray(nominal[:n], dtype=float).reshape(n, model.nu),
                unscored_nominal=np.zeros((0, model.nu), dtype=float),
                end_qpos=cell.data.qpos, end_qvel=cell.data.qvel,
                fields=fields, spill=cell.powder.lost, final_surface=surface, **cell.powder.particle_log(),
            )
        cell.controller.save(dest / "packets.npz")
        save(dest / "initial.json", info)
        save(dest / "result.json", result)
        return dict(status="ok", seed=seed, dest=str(dest), metrics=metrics, params=clean(params))
    except Exception as exc:
        return dict(status="error", seed=seed, dest=str(dest), error=repr(exc), params=clean(params),
                    seconds=round(time.time() - started, 2))


def _worker(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    dest, params = task
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return generate_one(Path(dest), params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=0)
    args = parser.parse_args()
    candidates = json.loads(args.candidates.read_text())
    if args.max_attempts:
        candidates = candidates[:args.max_attempts]
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    tasks = []
    for i, params in enumerate(candidates):
        name = f"ep{i:04d}_s{int(params['seed'])}"
        tasks.append((str(args.out / name), params))
    log_path = args.out / "run_log.jsonl"
    with simulation_pool(args.workers) as pool:
        futures = {pool.submit(_worker, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:
                row = dict(status="crash", error=repr(exc))
            results.append(row)
            with log_path.open("a") as log:
                log.write(json.dumps(clean(row), ensure_ascii=False) + "\n")
            print(json.dumps(clean(row), ensure_ascii=False)[:500], flush=True)
    save(args.out / "batch_summary.json", clean(dict(
        total=len(results), ok=sum(r.get("status") == "ok" for r in results),
        failed=sum(r.get("status") != "ok" for r in results), results=results)))


if __name__ == "__main__":
    main()
