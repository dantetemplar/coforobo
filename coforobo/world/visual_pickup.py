"""Closed-loop pickup from two onboard H2 head cameras. No external depth sensor."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import mujoco as mj
import numpy as np

from coforobo.world.grind import CycleError, PhaseTimeout
from coforobo.perception.head_camera import COLS, ROWS, StereoPair, capture, estimate, preview
from coforobo.world.motion import smooth_path
from coforobo.world.pickup import PickupCycle
from coforobo.world.pickup_bc import PickupPolicy, approach_from_park, park, place, poses, worker_model
from coforobo.world.pickup_motion import pickup_plan
from coforobo.world.robot import OUT


def retreat(cycle, open_fingers):
    # Undo the approach with the same motors. Do not reset the simulator or
    # move the holder back to its original location between attempts.
    if open_fingers:
        cycle.move("retry_open", .40, path="grasp", reverse=True)
        cycle.move("retry_open", .55, path="close", reverse=True)
    cycle.move("retry_clear", 1.45, path="approach", reverse=True)
    cycle.move("retry_park", 1.60, path="align", reverse=True)


def execute(model, policy, observe, *, lift_only=False, block_first=False, retry=True):
    start = park(model)
    head = model.joint("head_pitch_joint").qposadr.item()
    looking = start.copy()
    looking[head] = .82  # 47 degrees down, inside H2's 48 degree pitch limit
    cycle = PickupCycle(model, {"look": smooth_path([start, looking])}, initial_path="look")
    cycle.move("look", 1.2)
    estimates = []

    def keep_looking(path):
        def reference(t):
            target = path(t).copy()
            target[head] = looking[head]
            return target
        return reference

    for attempt in range(2):
        mj.mj_forward(model, cycle.data)
        pose = observe(cycle.data)
        estimates.append(pose)
        waypoints = policy(pose)
        paths = pickup_plan(model, waypoints, lift_only=lift_only)
        approach_from_park(model, paths)
        paths = {name: keep_looking(path) for name, path in paths.items()}
        cycle.paths = paths
        if block_first and not attempt:
            # Negative-control fault: fingers fail to close, not a forged sensor.
            opened = paths["approach"](1.)
            paths["close"] = paths["grasp"] = lambda _: opened
        cycle.move("align", 1.60)
        try:
            cycle.grasp()
        except PhaseTimeout as error:
            if not retry or error.phase not in ("approach", "grasp") or attempt or cycle.trace["mat_n"][-1] < 1:
                raise
            retreat(cycle, open_fingers=error.phase == "grasp")
            continue
        cycle.raise_holder()
        if not lift_only:
            cycle.transport()
        return cycle, np.stack(estimates)
    raise CycleError("Pickup attempts exhausted")


def summarize(cycle, truth, estimates):
    trace = cycle.trace
    error = estimates[0] - truth
    pickup = np.asarray(trace["phase"]) == "pickup"
    lift = np.asarray(trace["basket_xyz"])[pickup, 2] - cycle.floor_z
    return dict(pose=truth.tolist(), attempts=len(estimates),
                xy_error_mm=float(np.linalg.norm(error[:2]) * 1000), yaw_error_deg=float(abs(error[2])),
                lift_mm=float(lift[-1] * 1000),
                dose=cycle.dose, peak_fork_n=float(max(trace["fork_n"])))


def demo(pose, block_first=False):
    model = worker_model()
    place(model, pose)
    policy = PickupPolicy()
    views, pairs = [], []
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        def observe(data):
            pair = capture(renderer, data)
            prediction = estimate(pair)
            views.append(preview(pair, prediction))
            pairs.append(pair)
            return prediction

        cycle, estimates = execute(model, policy, observe, block_first=block_first)
    stem = "retry" if block_first else "vision"
    log = {k: np.asarray(v) for k, v in cycle.trace.items()}
    (OUT / stem).mkdir(exist_ok=True)
    np.savez_compressed(OUT / stem / f"{stem}.npz", **log, dt=cycle.dt, controller=stem,
                        estimate=estimates, truth=pose, views=views, rgb=[p.rgb for p in pairs],
                        origins=[p.origins for p in pairs], rotations=[p.rotations for p in pairs])
    cv2.imwrite(str(OUT / stem / f"{stem}_camera.jpg"), views[0][:, :, ::-1])
    print(json.dumps(summarize(cycle, pose, estimates), indent=2))


def test_pose(job):
    truth, noisy, full, seed = job
    model = worker_model()
    place(model, truth)

    def observe(data):
        with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
            pair = capture(renderer, data)
        if noisy:
            rng = np.random.default_rng(seed)
            pixels = pair.rgb * rng.uniform(.8, 1.2) + rng.normal(0., 5., pair.rgb.shape)
            pair = StereoPair(pixels.clip(0, 255).astype(np.uint8), pair.origins, pair.rotations)
        return estimate(pair)

    try:
        cycle, estimates = execute(model, PickupPolicy(), observe, lift_only=not full, retry=False)
        return summarize(cycle, truth, estimates)
    except (CycleError, ValueError) as error:
        return dict(pose=truth.tolist(), failure=str(error))


def benchmark(count, workers, noisy, full):
    # Each worker scans its own scene after physically moving the neck.
    jobs = [(pose, noisy, full, 413 + i) for i, pose in enumerate(poses(count, 103))]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(test_pose, jobs):
            print(result, flush=True)
            results.append(result)
    suffix = ("_noisy" if noisy else "") + ("_full" if full else "")
    (OUT / "vision" / f"vision_test{suffix}.json").write_text(json.dumps(results, indent=2))
    ok = [r for r in results if "failure" not in r]
    print(f"Passed: {len(ok)}/{len(results)}")
    if len(ok) != count:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                        help="Initial x, y (metres), axis angle (degrees); used only for simulation setup")
    parser.add_argument("--block-first", action="store_true", help="Test recovery after a stuck-open grasp")
    parser.add_argument("--test", type=int, help="Run this many randomized lift trials")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--noisy", action="store_true", help="Vary exposure and add RGB noise to both eyes")
    parser.add_argument("--full", action="store_true", help="Test the whole cycle instead of just pickup")
    args = parser.parse_args()
    if args.test is not None:
        if args.test < 1 or args.workers < 1 or args.pose or args.block_first:
            parser.error("--test requires positive counts, without --pose or --block-first")
        benchmark(args.test, args.workers, args.noisy, args.full)
    else:
        if args.noisy or args.full:
            parser.error("--noisy and --full require --test")
        demo(np.array(args.pose or [.384, .057, 48.]), args.block_first)
