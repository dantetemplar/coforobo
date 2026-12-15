"""Optional estimator for compliant H2 wrist control using only finger encoders.

Training labels come from the physical WBC referee. The deployed predictor has
no reference to the simulator, fork, object, force sensor or episode clock.
"""


from __future__ import annotations

from pathlib import Path

import numpy as np

from coforobo.paths import OUT

NIGHT = OUT / 'night'
TRAIN = ('warp_compliant_1.npz', 'warp_stream_v1.npz')
CHECKPOINT = NIGHT / 'wrist_observer_v1.npz'
# Local order within the 7-joint left hand: thumb base, middle proximal,
# middle distal and index distal. Include both sides of the grasp.
CHANNELS = (0, 3, 4, 6)


class WristObserver:
    def __init__(self, path: Path | str) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.weights = data['weights']
            self.intercept = float(data['intercept'])
            if not np.array_equal(data['channels'], CHANNELS):
                raise ValueError('Unexpected finger channels')
        if (self.weights.shape != (4,) or not np.isfinite(self.weights).all()
                or not np.isfinite(self.intercept)):
            raise ValueError('Invalid wrist estimator')

    def estimate(self, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
        """Estimate vertical reaction in N; meaningful only with closed fingers."""
        target = np.asarray(target)
        measured = np.asarray(measured)
        if (target.shape != measured.shape or target.shape[-1] != 7
                or not np.isfinite(target).all() or not np.isfinite(measured).all()):
            raise ValueError('Expected seven finite finger target/encoder pairs')
        error = (target-measured)[..., CHANNELS] * 1000
        estimate = error @ self.weights + self.intercept
        return np.where(target[..., 1] > .125, np.maximum(0., estimate), 0.)

    def fraction(self, target: np.ndarray, measured: np.ndarray) -> float:
        # Allow normal support, progressively back off only near high loads.
        return float(np.clip((float(self.estimate(target, measured)) - 7.)/4., 0., 1.))


def samples(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if float(data['dt']) != .02:
            raise ValueError('Expected a 50 Hz telemetry archive')
        # qpos_before[i+1] is the post-action measurement for step i.
        target = data['actions'][:-1, 24:31].astype(float)
        measured = data['qpos_before'][1:, 31:38].astype(float)
        labels = data['fork_n'][:-1].astype(float)
    if not (len(target) == len(measured) == len(labels)) or not np.isfinite(labels).all():
        raise ValueError('Incomplete training samples')
    return target, measured, labels


def fit(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError('Refusing to overwrite an existing wrist estimator')
    targets, measured, y = [np.concatenate(a) for a in zip(*(samples(NIGHT / f) for f in TRAIN))]
    closed = targets[:, 1] > .125
    x = (targets-measured)[closed][:, CHANNELS]*1000
    y = y[closed]
    # Weighted ridge. Earlier peak events matter more than many unloaded
    # samples, which would otherwise dominate the fit on a long trajectory.
    emphasis = 1. + 3.*(y > 8.)
    xbar = np.average(x, axis=0, weights=emphasis)
    ybar = np.average(y, weights=emphasis)
    gram = (x-xbar).T @ ((x-xbar) * emphasis[:, None])
    weights = np.linalg.solve(gram + 10*np.eye(x.shape[1]), (x-xbar).T @ ((y-ybar)*emphasis))
    intercept = ybar - xbar @ weights
    destination.parent.mkdir(exist_ok=True, parents=True)
    np.savez(destination, weights=weights, intercept=intercept, channels=CHANNELS,
             training=TRAIN, samples=len(y))


def evaluate(path: Path, predictor: WristObserver) -> dict[str, object]:
    target, measured, force = samples(path)
    closed = target[:, 1] > .125
    if not closed.any():
        raise ValueError('No closed grip')
    measured_force = force[closed]
    error = (target[closed, 0] - measured[closed, 0])*1000
    estimated = predictor.estimate(target, measured)[closed]
    peak = int(np.argmax(measured_force))
    over = measured_force > 12.
    return dict(file=path.name, train=path.name in TRAIN, samples=int(closed.sum()),
                mae_N=float(np.abs(estimated-measured_force).mean()),
                max_error_N=float(np.abs(estimated-measured_force).max()),
                true_peak_N=float(measured_force[peak]), estimated_at_peak_N=float(estimated[peak]),
                old_demand_at_peak=float(np.clip((error[peak]-3.)/4., 0., 1.)),
                new_demand_at_peak=float(np.clip((estimated[peak]-7.)/4., 0., 1.)),
                false_relief=int(((estimated > 7.) & (measured_force < 1.)).sum()),
                overloads=int(over.sum()), missed_overloads=int((over & (estimated <= 7.)).sum()))
