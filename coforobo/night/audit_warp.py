"""Recheck WBC-Mjlab logs at the 50 Hz sensor rate, independently of reward code."""
import argparse
import json
from pathlib import Path

import numpy as np

NIGHT = Path(__file__).resolve().parents[2] / 'out/night'
# Original two DINO trials predate saving the reset parameters in the archive.
ORIGINAL = np.array([.384, .057, 48., .004, -.003])


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def conditions(log):
    scene = log.get('scene', ORIGINAL)
    require(scene.shape == (5,) and np.isfinite(scene).all(), 'Invalid scene')
    return scene


def limits(log):
    stats = {}
    for key, limit, factor in [('fork_n', 12, 1), ('pad_n', 6, 1), ('travel', .008, 1000)]:
        x = log[key]
        require(x.ndim == 1 and x.size and np.isfinite(x).all(), f'Invalid {key} trace')
        stats[key] = dict(peak=float(x.max()*factor), samples_over=int((x > limit).sum()),
                          limit=limit*factor, peak_window_start_s=float(x.argmax()/50))
    return stats


def check(log):
    """Audit recorded contact, alignment and dose; not an instantaneous force check.

    qpos_before is sampled before each 20 ms action. The measurements at i
    describe the end of action i, so position i+1 belongs to measurement i.
    No orientation exists for the final post-step sample; require 75 complete
    independently synchronized return samples *before* that last sample.
    """
    require(not log.get('interrupted', False), 'Partial Warp log cannot establish success')
    stats = limits(log)
    require(not any(s['samples_over'] for s in stats.values()), 'Force or travel exceeded')
    require('qpos_before' in log, 'Cannot verify alignment without stored robot and holder state')
    require(float(log['dt']) == .02, 'Expected 50 Hz WBC log')
    scene = conditions(log)
    n = len(log['dose'])
    require(n >= 175+75, 'Not a full cycle')
    for name, dims in [('qpos_before', 60), ('actions', 45), ('basket_xyz', 3), ('grip_n', 3),
                       ('dose', 0), ('pad_n', 0), ('fork_n', 0), ('travel', 0),
                       ('relief_mm', 0), ('thumb_error', 0)]:
        expected = (n, dims) if dims else (n,)
        require(log[name].shape == expected and np.isfinite(log[name]).all(), f'Invalid {name}')
    require(log['picked'].item() and int(log['hold_frames']) >= 75, 'Online referee did not confirm return')
    q = log['qpos_before']
    xyz = log['basket_xyz']
    require(np.max(np.abs(q[1:, 53:56]-xyz[:-1])) < 1e-5, 'Inconsistent basket positions')
    require(np.max(np.abs(q[1:, 52]-log['travel'][:-1])) < 1e-6, 'Inconsistent switch readings')
    require(np.max(np.abs(q[0, 53:55]-scene[:2])) < 1e-5 and abs(q[0, 55]-1.065) < 1e-5,
            'Unexpected starting position')
    require(np.allclose(np.linalg.norm(q[:, 56:60], axis=1), 1., atol=1e-4), 'Bad holder quaternion')
    level = 1 - 2*np.square(q[1:, 57:59]).sum(axis=1) > .99863
    grasped = log['grip_n'].min(axis=1) > .5
    require(not grasped[0], 'Starts already grasped')
    fork, pad, travel = log['fork_n'], log['pad_n'], log['travel']
    height = xyz[:, 2] - xyz[0, 2]
    lifted = np.flatnonzero(grasped[:-1] & (height[:-1] > .11) & (fork[:-1] < .25) & level)
    contact = np.flatnonzero(fork > .25)
    require(lifted.size and contact.size and lifted[0] < contact[0], 'No separate lift before fork')
    require(grasped[lifted[0]:].all(), 'Lost three-finger contact')
    # WBC station geometry: the fixed translation moves fork and button together.
    chute = np.array([.416+scene[3], .265+scene[4], 1.19])
    offset = np.linalg.norm(xyz[:-1]-chute, axis=1)
    seated = (fork[:-1] > .25) & (offset < .006) & level & grasped[:-1]
    pressing = (travel[:-1] >= .004) & (pad[:-1] > .2) & seated
    dose = log['dose']
    filling = np.flatnonzero(dose > 0)
    require(filling.size and dose[-1] == 1., 'Missing completed dose')
    start = int(filling[0])
    end = start+175
    require(start >= 3 and end <= n-76, 'Insufficient press or hold window')
    require((offset[start-3:end] < .006).all(), 'Basket outside 6 mm alignment tolerance')
    require(pressing[start-3:start+1].all(), 'No sustained 80 ms press at dose start')
    require(seated[start:end].all(), 'Lost fork support during dose')
    expected = np.clip((np.arange(n)-start+1)/175, 0, 1)
    require(np.max(np.abs(dose-expected)) < 1e-6, 'Wrong dose progression')
    delta = xyz[-76:] - [.39, 0., 1.037]
    require((np.abs(delta[:, :2]) < [.127, .084]).all() and (delta[:, 2] > .09).all()
            and (delta[:, 2] < .18).all() and level[-75:].all(), 'Not level over mat')
    require((fork[-76:] < .25).all() and (pad[-76:] < .2).all() and (travel[-76:] < .0005).all(),
            'Not detached from station')
    spread = float(np.ptp(xyz[-75:], axis=0).max())
    require(height[-1] >= .11 and spread <= .006, 'Insufficient final height or unstable return')
    relief = log['relief_mm']
    require(relief.min() >= 0 and relief.max() <= float(log['max_relief_mm'])+1e-8, 'Invalid wrist relief')
    result = dict(steps=n, samples_hz=50, dose_start_s=(start+1)/50, dose_end_s=end/50,
                  final_lift_mm=float(height[-1]*1000), spread_mm=spread*1000,
                  peak_relief_mm=float(relief.max()), hold_frames=int(log['hold_frames']),
                  min_grip_n=float(log['grip_n'][lifted[0]:].min()), limits=stats)
    if 'stream_active' in log:
        require('action_jump_rad' in log and log['action_jump_rad'].max() <= .025, 'Action jump')
        require(len(log['stream_active'])*5 == n, 'Invalid streaming command count')
        idx = np.flatnonzero(log['stream_active'])
        result['correction_ms'] = int(idx[0]*100) if len(idx) else None
        result['images'] = len(log['image_ms'])
        if 'disturbance' in log:
            ms = int(log['disturbance'][0])
            result['shift_mm'] = float(1000*np.linalg.norm(q[185, 53:55] - q[ms//20, 53:55]))
            if len(idx):
                result['delay_ms'] = result['correction_ms'] - ms
    return result


def compare(base, candidate):
    # Only for the matched before/after compliance study, never the pushed trial.
    require('disturbance' not in base and 'disturbance' not in candidate, 'Different perturbation conditions')
    require(np.array_equal(conditions(base), conditions(candidate)), 'Different scenes')
    require(base['actions'].shape == candidate['actions'].shape, 'Different lengths')
    # The visual key at later points can change; compare rather than assume.
    a, b = limits(base)['fork_n'], limits(candidate)['fork_n']
    return dict(initial=a, compliant=b, peak_reduction_pct=100*(1-b['peak']/a['peak']),
                max_command_delta_rad=float(np.max(np.abs(base['actions']-candidate['actions']))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path, nargs='?', default=NIGHT / 'warp_compliant_1.npz')
    p.add_argument('--compare', type=Path, help='Original unperturbed baseline (same reset only)')
    args = p.parse_args()
    log = load(args.path)
    report = check(log)
    if args.compare:
        report['comparison'] = compare(load(args.compare), log)
    print(json.dumps(report, indent=2, allow_nan=False))
