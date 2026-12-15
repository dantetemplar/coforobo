"""Physical task verification. No success flags, stage times or expected gestures from the planner."""


from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.audit.barista import assess as grind_score
from coforobo.env.powder import Batch, Powder
from coforobo.env.tamp_scene import PATCHES, STROKE, compact
from coforobo.types import JsonObject, Trace


def assess(log: Trace, failure: str | None = None, *, batch: Batch | None = None, material: Powder | None = None, prefix_end: int = 28200) -> JsonObject:
    n = len(log['dose'])
    report: JsonObject = dict(samples=n, task_success=False)
    if not 1500 <= prefix_end <= n or failure or log['interrupted']:
        return dict(report, failure=failure or 'Incomplete physical cycle')
    q = log['qpos']
    if q.shape != (n, 67) or not np.isfinite(q).all() or float(log['dt']) != .001:
        raise ValueError('Bad pose sample')
    prefix = {k: log[k][:prefix_end] for k in ('grip_n', 'mat_n', 'fork_n', 'pad_n', 'basket_xyz', 'travel', 'dose',
                                           'ctrl', 'steady')}
    prefix.update(qpos=q[:prefix_end, :60], dt=.001)
    grind = grind_score(prefix, log['truth'], None, vectors=log['force_vectors'][:prefix_end],
                        variable_native=material is not None)
    report['grinding'] = grind
    if not grind['task_success']:
        return dict(report, failure=grind['failure'])
    for key in ('tamp_n', 'park_n', 'base_n', 'heel_n', 'shear_n', 'depth', 'right_n'):
        x = log[key]
        shape = (n, 3) if key == 'right_n' else (n, PATCHES) if key == 'depth' and batch else (n,)
        if x.shape != shape or not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError('Bad contact trace: '+key)
    tamp = log['tamp_n']
    patches = log['patch_n']
    if patches.shape != (n, PATCHES) or not np.isfinite(patches).all() or (patches < 0.).any():
        raise ValueError('Bad puck samples')
    np.testing.assert_allclose(patches.sum(axis=1), tamp, atol=1e-8, rtol=0.)
    depth = log['depth']
    if batch is None:
        expected = np.fromiter((compact(z, f) for z, f in zip(depth[:-1], tamp[:-1])), float)
        fraction = depth[-1]/STROKE
    else:
        powder = material if material is not None else Powder(batch)
        np.testing.assert_array_equal(powder.initial, log['initial_height'])
        expected = np.array([powder.advance(f) for f in patches[:-1]])
        fraction = depth[-1]/powder.stroke
    np.testing.assert_allclose(depth[1:], expected, atol=1e-10, rtol=0.)
    if np.any(depth[0] != 0.) or not np.allclose(np.linalg.norm(q[:, 63:], axis=1), 1., atol=1e-5):
        raise ValueError('Bad tamper or material reset')
    errors = []

    def require(ok: bool | np.bool_, reason: str) -> None:
        if not ok:
            errors.append(reason)

    def finish() -> JsonObject:
        return dict(report, failure='; '.join(errors)) if errors else dict(report, task_success=True)

    right = log['right_n'].sum(1)
    platform = log['base_n']
    park = log['park_n']
    height = q[:, 62]-q[0, 62]
    delta = q[:, 60:63]-q[:, 53:56]
    basket = Rotation.from_quat(q[:, [57, 58, 59, 56]])
    tool = Rotation.from_quat(q[:, [64, 65, 66, 63]])
    relative = basket.inv()*tool
    if not isinstance(relative, Rotation):
        raise TypeError("Invalid relative rotation")
    tilt = np.degrees(np.arccos(relative.as_matrix()[:, 2, 2].clip(-1., 1.)))
    offset = 1000*np.linalg.norm(basket.inv().apply(delta)[:, :2], axis=1)
    require((log['grip_n'][prefix_end:] > .5).all(), 'Left grasp lost')
    require((log['dose'][prefix_end:] == 1.).all() and (log['fork_n'][prefix_end:] < .25).all(), 'Not a loaded return')
    require((basket.as_matrix()[prefix_end:, 2, 2] >= np.cos(np.deg2rad(3))).all(), 'Tilted loaded basket')
    require((right[:prefix_end] < .1).all(), 'Premature tamper grasp')
    lifted = (height > .060) & (park < .1) & (right > .5)
    loaded = np.flatnonzero(tamp > .5)
    require(len(loaded) >= 250 and loaded[0] > prefix_end, 'No sustained tamp on coffee')
    if not len(loaded):
        return finish()
    start, end = loaded[0], loaded[-1]
    # Sum pressure over the stroke, not just at a single edge contact.
    impulses = patches[loaded].sum(0)*.001
    angles = np.arange(6)*np.pi/3
    cop = .019*impulses[1:] @ np.column_stack((np.cos(angles), np.sin(angles)))/impulses.sum()
    require((impulses > 0).all(), 'Not all coffee zones loaded')
    report.update(zone_Ns=impulses.tolist(), pressure_center_mm=float(1000*np.linalg.norm(cop)),
                  all_zones_ms=int((patches[loaded].min(1) > 0).sum()))
    require(lifted[:start].any() and lifted[end+1:].any(), 'No controlled lift or withdrawal')
    require(np.all((height < .010) | (right > .5)), 'Airborne tamper without hand contact')
    require(np.all(park[loaded] < .1) and np.all(right[loaded] > .5), 'Missing active pressure')
    require(np.all(platform[loaded] > .5) and np.all(log['heel_n'][loaded] > .1), 'Unstable mat support')
    require(np.all(np.abs(q[loaded, 53:55]-[.39, 0.]) < [.127, .084]), 'Outside mat')
    require(np.all(tilt[loaded] < 2.) and np.all(offset[loaded] < 2.), 'Off-center or tilted tamp')
    require(np.mean(fraction) >= .9 and not (np.diff(loaded) > 20).any(), 'Incomplete or repeated compression')
    if batch is not None:
        from coforobo.env.powder import LIP
        insertion = LIP-basket.inv().apply(delta)[loaded, 2]
        final = powder.initial-depth[-1]
        report.update(initial_relief_mm=float(np.ptp(powder.initial)*1000), final_relief_mm=float(np.ptp(final)*1000),
                      inserted_mm=float(insertion.max()*1000), mean_fraction=float(fraction.mean()),
                      least_fraction=float(fraction.min()), zone_depth_mm=(depth[-1]*1000).tolist())
        require(insertion.max() > 0 and final.max() < LIP, 'Did not enter the basket')
        require(fraction.min() >= .80, 'Underfilled pressure zone')
    require(n-end > 500 and np.all(park[-500:] > .5) and np.all(right[-500:] < .1)
            and np.all(platform[-500:] > .5) and np.linalg.norm(q[-1, 60:62]-q[0, 60:62]) < .01
            and tool.as_matrix()[-1, 2, 2] > .999, 'Tamper not returned and released')
    report.update(tamp_start_ms=int(start), tamp_end_ms=int(end+1), contact_ms=len(loaded),
                  compression_mm=float(np.mean(depth[-1])*1000), peak_N=float(tamp.max()),
                  peak_100ms_N=float(np.convolve(tamp, np.ones(100)/100, 'valid').max()),
                  peak_right_grip_N=float(right.max()), max_offset_mm=float(offset[loaded].max()),
                  initial_tilt_deg=float(tilt[start]), max_tilt_deg=float(tilt[loaded].max()),
                  base_min_N=float(platform[loaded].min()), heel_min_N=float(log['heel_n'][loaded].min()),
                  lift_mm=float(height.max()*1000), lateral_travel_mm=float(np.ptp(delta[loaded, :2], axis=0).max()*1000))
    return finish()
