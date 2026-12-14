"""Barista v2: event-based physical assessment for both solvers. Never actor input."""
import numpy as np

VERSION = 'barista-v2'
WEIGHT = .380 * 9.81
# Tukey outer fences on *episode peaks*, for retrospective review only.
# Native: dual_66742, all 18; Warp: warp_9741/*stream_v1.npz, all 9.
# Neither an equipment rating, a reward threshold nor a pass/fail condition.
NATIVE_20, NATIVE_1, WARP_20 = 14.522776, 16.636168, 14.810680


def condition(seed, index, suite):
    """Change only the impulse within a pair; reset both tool and station between pairs."""
    if suite in ('reset', 'reset_xy'):
        from experiments.common.demo import reset_scene
        if index != 0:
            raise ValueError('Use a new seed for each demonstration')
        return reset_scene(seed, vary_station=suite == 'reset_xy'), None
    from coforobo.night.night_trial import condition as sample
    if suite not in ('push', 'stationary'):
        raise ValueError('Unknown disturbance')
    pose, impulse = sample(seed, index, 'push')
    return pose, impulse if suite == 'push' else None


def windows(log, vectors=None):
    """Norm *after* averaging the force vector. Do not lose a short final interval."""
    if vectors is None:
        return np.column_stack((log['fork_n'], log['pad_n']))
    vectors = np.asarray(vectors)
    if not vectors.size:
        return np.empty((0, 2))
    if vectors.shape != (len(log['dose']), 2, 3) or not np.isfinite(vectors).all():
        raise ValueError('Invalid native vector measurements')
    starts = np.arange(0, len(vectors), 20)
    means = np.add.reduceat(vectors, starts) / np.minimum(20, len(vectors)-starts)[:, None, None]
    return np.linalg.norm(means, axis=2)


def contact_diagnostics(log, vectors=None):
    forces = windows(log, vectors)
    if not len(forces) or not np.isfinite(forces).all() or (forces < 0).any():
        raise ValueError('Missing or invalid load data')
    fork = forces[:, 0]
    fence = WARP_20 if vectors is None else NATIVE_20
    unusual = np.flatnonzero(fork > fence)
    alerts = [20*(int(unusual[0])+1)] if unusual.size else []
    info = dict(peak_20ms_N=float(fork.max()), peak_at_ms=20*int(fork.argmax()),
                pad_peak_20ms_N=float(forces[:, 1].max()))
    if vectors is not None:
        peak = np.linalg.norm(np.asarray(vectors)[:, 0], axis=1)
        high = np.flatnonzero(peak > NATIVE_1)
        if high.size:
            alerts.append(int(high[0])+1)
        info.update(peak_1ms_N=float(peak.max()), normal_peak_N=float(np.max(log['fork_n'])),
                    last_window_ms=len(vectors) % 20 or 20)
    return dict(**info, review=bool(alerts), first_alert_ms=min(alerts) if alerts else None)


def adaptation(log, push, warp):
    times = np.asarray(log.get('image_ms', []))
    active = np.flatnonzero(log.get('stream_active', []))
    locked = np.flatnonzero(log.get('stream_locked', []))
    at = int(active[0])*100 if active.size else None
    result = dict(images=len(times), correction_ms=at, lock_ms=int(locked[0])*100 if locked.size else None,
                  false_correction=bool(at is not None and (push is None or at < push[0])))
    if push is not None:
        start = int(push[0])
        after = times[times > start]
        result.update(first_frame_after_ms=int(after[0])-start if after.size else None,
                      reaction_ms=at-start if at is not None and at >= start else None)
        # Measured motion of the *plant*, for the report only. Stop before grasp.
        q = log['qpos_before' if warp else 'qpos']
        stride = 20 if warp else 1
        if len(q)*stride > 3700:
            delta = q[3700//stride, 53:55]-q[start//stride, 53:55]
            result['shift_mm'] = float(1000*np.linalg.norm(delta))
    return result


def run_warp(run, env, actor, camera, scene, push, target):
    """Use the sealed WBC runner for physics, but own the post-run verdict."""
    from coforobo.night.audit_warp import load
    partial = target.with_suffix('.partial.npz')
    if target.exists() or partial.exists():
        raise FileExistsError(target)
    failure = None
    try:
        run(env, actor, camera, 28., disturbance=push, dino=True,
            output=target, stream='stream_v1', scene=scene)
    except (ValueError, RuntimeError) as error:
        # The legacy aggregate check happens AFTER writing the full record.
        # Button travel and force are rechecked directly below. Never ignore
        # a partial run, an infrastructure error or an unrelated refusal.
        if str(error) == 'Exceeded force or travel limit' and target.exists():
            pass
        elif str(error).startswith(('Unfamiliar joint history', 'Stereo scene inconsistent',
                                    'Missing binocular', 'Discontinuous action', 'No verified grasp',
                                    'Incomplete cycle')) and (target.exists() or partial.exists()):
            failure = str(error)
        else:
            raise
    log = load(target if target.exists() else partial)
    log['grinder_xy'] = scene[3:]
    return log, assess(log, scene, push, failure=failure)


def assess(log, scene, push, *, vectors=None, failure=None, variable_native=False, bare_seed=None):
    """Check ordered physical events, not scheduled motion phases. Retain all reasons."""
    warp = vectors is None
    hz = 50 if warp else 1000
    n = len(log['dose'])
    scene = np.asarray(scene)
    if scene.shape != (5,) or not np.isfinite(scene).all() or not n or float(log['dt']) != 1/hz:
        raise ValueError('Invalid reset or sample rate')
    qkey = 'qpos_before' if warp else 'qpos'
    for key, width in [(qkey, 60), ('grip_n', 3), ('basket_xyz', 3), ('travel', 0), ('pad_n', 0),
                       ('dose', 0), ('fork_n', 0), ('actions' if warp else 'ctrl', 45)]:
        x = log[key]
        if x.shape != ((n, width) if width else (n,)) or not np.isfinite(x).all():
            raise ValueError(f'Bad {key} trace')
    q = log[qkey]
    xyz, travel, dose = log['basket_xyz'], log['travel'], log['dose']
    grip = log['grip_n'].min(1) > .5
    fork, pad = log['fork_n'], log['pad_n']
    if bare_seed is not None:
        from experiments.common.bare import BareStation
        cfg = BareStation.draw(bare_seed)
        if warp or not variable_native or not np.array_equal(scene,cfg.pose):
            raise ValueError('Different inclined reset')
        # Validate all seven coordinates against an independent reset, not a
        # height read from the trial. The actual lift thresholds are unchanged.
        model,_ = cfg.build()
        np.testing.assert_array_equal(q[0,53:60],model.qpos0[53:60])
    elif not np.allclose(q[0, 53:56], [*scene[:2], 1.065], atol=1e-5, rtol=0):
        raise ValueError('Unexpected initial tool pose')
    if not np.allclose(np.linalg.norm(q[:, 56:60], axis=1), 1., atol=1e-4):
        raise ValueError('Bad holder quaternion')
    # WBC measures contacts after each action. No final post-step quaternion exists.
    poses = q[1:] if warp else q
    m = len(poses)
    if not (np.allclose(poses[:, 53:56], xyz[:m], atol=1e-5, rtol=0) and
            np.allclose(poses[:, 52], travel[:m], atol=1e-6, rtol=0)):
        raise ValueError('Unsynchronized positions or button readings')
    tilt = np.rad2deg(np.arccos(np.clip(1.-2.*np.square(poses[:, 57:59]).sum(1), -1., 1.)))
    level = tilt <= 3.
    station = log.get('station_xy')
    if station is not None:
        if station.shape != (n, 2) or not np.isfinite(station).all() or not np.array_equal(station[0], scene[3:]):
            raise ValueError('Invalid fixture record')
        chute = np.tile([.416, .265, 1.190], (n, 1))
        chute[:, :2] += station
    else:
        chute = [.416+scene[3], .265+scene[4], 1.190]
    distance = np.linalg.norm(xyz-chute, axis=1)
    height = xyz[:, 2]-q[0, 55]
    lifted = grip[:m] & level & (fork[:m] < .25) & (height[:m] > .11)
    if not warp:
        lifted &= log['mat_n'][:m] < .1
    seated = grip[:m] & level & (fork[:m] > .25) & (distance[:m] < .006)
    pressing = seated & (pad[:m] > .2) & (travel[:m] >= .004)
    lift, support, fill = [np.flatnonzero(mask) for mask in (lifted, fork > .25, dose > 0.)]
    errors = [failure] if failure else []

    def require(ok, reason):
        if not ok:
            errors.append(reason)

    complete = n >= round(1.5*hz) if variable_native and not warp else n == (1400 if warp else 28200)
    require(not log.get('interrupted', False) and complete, 'Incomplete episode')
    require(not grip[0] and lift.size and support.size and lift[0] < support[0], 'No separate pickup')
    if lift.size:
        require(grip[lift[0]:].all() and (height[lift[0]:] >= .095).all(), 'Lost grasp or dropped tool')
        if not warp:
            require((log['mat_n'][lift[0]:] < .1).all(), 'Returned to mat prematurely')
    if warp and not log.get('interrupted', False):
        require(log['picked'] and int(log['hold_frames']) >= 75, 'Missing online return confirmation')
        decisions = log['motor_codes'] if 'motor_codes' in log else log['stream_active']
        require(log['action_jump_rad'].max() <= .025 and len(decisions)*5 == n, 'Invalid command stream')
        require(0 <= log['relief_mm'].min() and log['relief_mm'].max() <= float(log['max_relief_mm'])+1e-8,
                'Wrist correction outside bounds')
    contact = contact_diagnostics(log, vectors)
    require(travel.max() <= .008 and pad.max() <= 6. and contact['pad_peak_20ms_N'] <= 6., 'Button overload')
    require(not ((pad[:m] > .2) & ~seated).any(), 'Button pressed without seated basket')
    hold = round(1.5*hz)
    duration = round(3.5*hz)
    press = round(.08*hz)
    start = int(fill[0]) if fill.size else n
    end = start+duration
    report = dict(criterion=VERSION if bare_seed is None else VERSION+'-inclined',
                  contact=contact, adaptation=adaptation(log, push, warp),
                  lift_mm=float(1000*height[-1]), travel_mm=float(1000*travel.max()),
                  dose=float(dose[-1]), samples=n)
    require(dose[-1] == 1. and end <= m-hold and start >= press-1, 'No complete fixed dose')
    if fill.size:
        require(start >= press-1 and start < m and pressing[start-press+1:start+1].all(), 'No sustained press')
        require(np.allclose(dose, np.clip((np.arange(n)-start+1)/duration, 0, 1), atol=1e-6, rtol=0),
                'Interrupted dose')
        require(end <= m and seated[start:end].all(), 'Lost support or alignment')
        report['max_alignment_error_mm'] = float(1000*distance[start:end].max())
        if start < m:
            report['max_loaded_tilt_deg'] = float(tilt[start:].max())
            require(level[start:].all(), 'Tilted loaded basket')
    delta = xyz-[.39, 0., 1.037]
    over_mat = (np.abs(delta[:, :2]) < [.127, .084]).all(1) & (delta[:, 2] > .09) & (delta[:, 2] < .18)
    free = (fork < .25) & (pad < .2) & (travel < .0005)
    spread = float(np.ptp(xyz[-hold:], axis=0).max())
    report['spread_mm'] = 1000*spread
    require(m >= hold and (free & over_mat & grip)[m-hold:].all() and level[-hold:].all()
            and height[-1] >= .11 and spread <= .006, 'Unstable return over mat')
    if not warp:
        require(log['steady'][-hold:].all(), 'Still moving at return')
    report['task_success'] = not errors
    if errors:
        report['failure'] = '; '.join(errors)
    return report
