"""Fit the bimanual action field and encoder residual model offline."""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import make_lsq_spline

from coforobo.policies.motor_policy import basis
from coforobo.perception.stereo_model import CENTER, SCALE

OUT = Path(__file__).resolve().parents[2] / 'out'


def train():
    with np.load(OUT / 'policy/policy_actions.npz') as data:
        x = (data['x'] - CENTER) / SCALE
        actions = data['y']
        verified = data['verified']
        residuals = data['measured'] - actions[verified]
        ms, labels = data['ms'], data['labels']
    # Fit a tensor product basis on continuous progress x visual context.
    features = basis(x)
    solve = np.linalg.solve(features.T @ features + .001*np.eye(features.shape[1]), features.T)
    # Center before ridge regression so constant joints remain constant.
    mean = actions.mean(0)
    beta = np.tensordot(solve, actions - mean, axes=1)
    beta[0] += mean
    # 40 ms spacing; no trajectory, scene coordinates or phase table at inference.
    knots = np.r_[[0]*4, np.arange(40, ms[-1]-20, 40), [ms[-1]]*4].astype(float)
    fit = make_lsq_spline(ms, beta.transpose(1, 0, 2), knots, method='norm-eq')
    feedback = make_lsq_spline(ms, residuals.mean(0), knots, method='norm-eq')
    noise = np.maximum(.003, abs(residuals - feedback(ms)).max((0, 1)) / 3)
    scan = ms[labels == 'look'][-1]
    weights = fit.c.transpose(1, 0, 2)
    np.savez_compressed(OUT / 'policy/motor_bc.npz', weights=weights, knots=knots, noise=noise,
                        feedback=feedback.c, scan=scan, start=actions[0, 0])
    # Labels for the independent referee & video titles only.
    change = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    np.savez(OUT / 'policy_referee.npz', ms=np.r_[0, ms[change[1:]-1]+1], phase=labels[change])
    report = dict(ik_plans=len(actions), physical=len(verified), scan_ms=int(scan),
                  knots=len(knots), features=len(features[0]))
    print(report)
    (OUT / 'policy/motor_training.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    train()
