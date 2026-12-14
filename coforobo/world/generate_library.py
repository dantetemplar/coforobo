"""Re-solve and physically screen multiple DK1 carries for the H2 teacher."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json

import mujoco as mj
import numpy as np

from coforobo.world.cycle_scene import CYCLE_SCENE
from coforobo.world.demonstrations import TRACKS
from coforobo.world.grind import Cycle, CycleError
from coforobo.world.motion import plan
from coforobo.world.retarget import OUT, ROBOT, SCENE, TRAJECTORY, map_to_station, solve

LIBRARY = OUT / "teachers"


@lru_cache(maxsize=1)
def models():
    source = mj.MjModel.from_xml_path(str(SCENE))
    model = mj.MjModel.from_xml_path(str(CYCLE_SCENE))
    return source, model, model.body("grinder").pos.copy()


def generate(job):
    ep, dx, dy = job
    source, model, origin = models()
    model.body("grinder").pos[:] = origin + np.array([dx, dy, 0]) / 1000
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    target = data.site("dose_target").xpos.copy()
    np.testing.assert_allclose(target[:2], origin[:2] + np.array([dx, dy]) / 1000)
    name = f"dk1_{ep:02d}_x{dx:+03d}_y{dy:+03d}"
    split = "train" if ep < 7 else "test"
    record = dict(name=name, episode=ep, split=split, grinder_mm=[dx, dy])
    with np.load(TRAJECTORY if ep == 0 else TRACKS / f"dk1_{ep:02d}.npz") as f:
        uv = f["uv"]
    goals = map_to_station(uv, target)
    poses, actual, tilt = solve(source, goals)
    error = np.linalg.norm(actual - goals, axis=1).max()
    try:
        if not np.isfinite(poses).all() or error > .002 or tilt.max() > 3:
            raise CycleError(f"IK: {1000 * error:.2f} mm, {tilt.max():.2f} deg")
        log = Cycle(model, plan(model, source, poses)).run()
    except (CycleError, ValueError) as err:
        return dict(record, failed=str(err))
    path = LIBRARY / f"{name}.npz"
    np.savez_compressed(path, dt=model.opt.timestep, **log)
    return dict(record, peak_mm=round(1000 * log["travel"].max(), 3),
                force_n=round(log["fork_n"].max(), 3), frames=len(log["phase"]))


def jobs():
    rng = np.random.default_rng(42)
    for ep in range(9):
        yield ep, 0, 0
        for sign in (-1, 1):
            yield ep, sign * int(rng.integers(3, 10)), int(rng.integers(-10, 11))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if ROBOT != "h2":
        parser.error("The WBC library requires H2")
    LIBRARY.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(generate, jobs()):
            print(record, flush=True)
            records.append(record)
    (LIBRARY / "manifest.json").write_text(json.dumps(records, indent=2))
    print("Passed:", sum("failed" not in r for r in records), "/", len(records))
