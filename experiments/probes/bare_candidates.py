"""Deterministic candidate sampler for diverse bare-cell teacher trajectories."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from coforobo.env.demo import reset_scene


def _pose_for(seed: int, rng: np.random.Generator, x_range=(.360, .400), y_range=(.022, .085), yaw_range=(30., 60.)) -> list[float]:
    base = reset_scene(seed, vary_station=True)
    for _ in range(256):
        x = float(rng.uniform(*x_range))
        y = float(rng.uniform(*y_range))
        yaw = float(rng.uniform(*yaw_range))
        a = np.deg2rad(yaw)
        end = np.array([x, y]) - .175 * np.array([np.cos(a), np.sin(a)])
        # Handle and basket footprint inside the mat, with the same 12 mm margin as reset_scene.
        if np.all(np.abs(end - [.39, 0.]) + .012 <= [.17, .127]):
            return [x, y, yaw, float(base[3]), float(base[4])]
    raise ValueError("No valid extended pose")


def _tamp_variation(rng: np.random.Generator, p: dict[str, Any], *, extreme: bool = False) -> dict[str, Any]:
    if rng.random() < (0.8 if extreme else 0.45):
        p["yaw_end"] = round(float(rng.uniform(45. if extreme else 52., 88. if extreme else 78.)), 3)
    if rng.random() < (0.8 if extreme else 0.45):
        p["press_limit"] = round(float(rng.uniform(50.5, 60. if extreme else 70.)), 3)
    if rng.random() < (0.8 if extreme else 0.45):
        p["plateau"] = round(float(rng.uniform(38., 45. if extreme else 52.)), 3)
    return p


def make_candidates(total: int = 150, rng_seed: int = 20261215) -> list[dict[str, Any]]:
    rng = np.random.default_rng(rng_seed)
    counts = dict(
        baseline=max(10, total * 10 // 100),
        grasp=max(15, total * 17 // 100),
        fork=max(15, total * 14 // 100),
        pose=max(15, total * 14 // 100),
        borderline=max(20, total * 24 // 100),
        recovery=max(20, total * 21 // 100),
    )
    # Adjust rounding to requested total.
    while sum(counts.values()) > total:
        key = max(counts, key=counts.get)
        counts[key] -= 1
    while sum(counts.values()) < total:
        counts["borderline"] += 1
    candidates: list[dict[str, Any]] = []
    idx = 0
    seed_base = 17890000
    for category, amount in counts.items():
        for j in range(amount):
            seed = seed_base + idx
            idx += 1
            p: dict[str, Any] = dict(seed=seed, category=category, candidate_id=idx)
            if category == "baseline":
                p["land_yaw_deg"] = round(float(rng.uniform(-12.5, -7.5)), 3)
                p["radius_mm"] = round(float(rng.uniform(1.4, 1.9)), 3)
                p["direction"] = float(rng.choice([-1., 1.]))
                p["relief_mm"] = round(float(rng.uniform(1.0, 1.55)), 3)
                _tamp_variation(rng, p)
            elif category == "grasp":
                # Selected calibrated grasp is 0; other rows are the candidate hull profiles.
                p["grasp_candidate"] = int(rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]))
                p["relief_mm"] = round(float(rng.uniform(.85, 1.75)), 3)
                p["land_yaw_deg"] = round(float(rng.uniform(-13.5, -6.5)), 3)
                p["radius_mm"] = round(float(rng.uniform(1.35, 1.95)), 3)
                p["direction"] = float(rng.choice([-1., 1.]))
                p["carry_yaw"] = round(float(rng.uniform(1.0, 3.0)), 3)
                _tamp_variation(rng, p)
            elif category == "fork":
                p["relief_mm"] = round(float(rng.uniform(.25, 1.95)), 3)
                p["carry_yaw"] = round(float(rng.uniform(.0, 4.0)), 3)
                p["incline"] = round(float(rng.uniform(8.5, 9.8)), 3)
                p["raise_mm"] = round(float(rng.uniform(3.4, 4.6)), 3)
                p["clearance_side"] = round(float(rng.uniform(7.5, 10.5)), 3)
                p["clearance_down"] = round(float(rng.uniform(3.5, 6.5)), 3)
                p["land_yaw_deg"] = round(float(rng.uniform(-13.5, -6.5)), 3)
                p["radius_mm"] = round(float(rng.uniform(1.35, 1.95)), 3)
                _tamp_variation(rng, p)
            elif category == "pose":
                p["pose"] = _pose_for(seed, rng)
                p["relief_mm"] = round(float(rng.uniform(.85, 1.75)), 3)
                p["carry_yaw"] = round(float(rng.uniform(.8, 3.2)), 3)
                p["land_yaw_deg"] = round(float(rng.uniform(-13.5, -6.5)), 3)
                p["radius_mm"] = round(float(rng.uniform(1.35, 1.95)), 3)
                p["direction"] = float(rng.choice([-1., 1.]))
                _tamp_variation(rng, p)
            elif category == "borderline":
                p["lean"] = round(float(rng.uniform(.075, .160)), 4)
                p["sink_mm"] = round(float(rng.uniform(.02, .55)), 3)
                p["sigma"] = round(float(rng.uniform(2., 55.)), 2)
                p["land_yaw_deg"] = round(float(rng.uniform(-14.3, -5.7)), 3)
                p["land_x_mm"] = round(float(rng.uniform(400., 434.)), 2)
                p["land_y_mm"] = round(float(rng.uniform(30., 70.)), 2)
                p["radius_mm"] = round(float(rng.uniform(1.15, 2.10)), 3)
                p["direction"] = float(rng.choice([-1., 1.]))
                p["relief_mm"] = round(float(rng.uniform(.8, 1.8)), 3)
                _tamp_variation(rng, p, extreme=True)
            elif category == "recovery":
                angle = float(rng.uniform(0., 2. * np.pi))
                mag = float(rng.uniform(2., 12.))
                p["turn_error_mm"] = [round(mag * float(np.cos(angle)), 3), round(mag * float(np.sin(angle)), 3)]
                p["lean"] = round(float(rng.uniform(.085, .150)), 4)
                p["sink_mm"] = round(float(rng.uniform(.08, .48)), 3)
                p["sigma"] = round(float(rng.uniform(5., 50.)), 2)
                p["land_yaw_deg"] = round(float(rng.uniform(-13.5, -6.5)), 3)
                p["land_x_mm"] = round(float(rng.uniform(405., 430.)), 2)
                p["land_y_mm"] = round(float(rng.uniform(35., 65.)), 2)
                p["radius_mm"] = round(float(rng.uniform(1.3, 2.0)), 3)
                p["relief_mm"] = round(float(rng.uniform(.8, 1.8)), 3)
                _tamp_variation(rng, p)
            candidates.append(p)
    rng.shuffle(candidates)
    return candidates


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total", type=int, default=150)
    ap.add_argument("--rng-seed", type=int, default=20261215)
    ap.add_argument("--test", type=int, default=0, help="write only first N spread across categories")
    a = ap.parse_args()
    items = make_candidates(a.total, a.rng_seed)
    if a.test:
        seen: dict[str, int] = {}
        picked = []
        for item in items:
            cat = item["category"]
            if seen.get(cat, 0) < max(1, a.test // 6):
                picked.append(item)
                seen[cat] = seen.get(cat, 0) + 1
            if len(picked) >= a.test:
                break
        items = picked
    a.out.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(len(items), a.out)


if __name__ == "__main__":
    main()
