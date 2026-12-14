"""Optional estimator for compliant H2 wrist control using only finger encoders.

Training labels come from the physical WBC referee. The deployed predictor has
no reference to the simulator, fork, object, force sensor or episode clock.
"""
import argparse
import json
from pathlib import Path

import numpy as np

NIGHT = Path(__file__).resolve().parents[2] / 'out/night'
TRAIN = ('warp_compliant_1.npz', 'warp_stream_v1.npz')
CHECKPOINT = NIGHT / 'wrist_observer_v1.npz'
# Local order within the 7-joint left hand: thumb base, middle proximal,
# middle distal and index distal. Include both sides of the grasp.
CHANNELS = (0, 3, 4, 6)


class WristObserver:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.weights = data['weights']
            self.intercept = float(data['intercept'])
            if not np.array_equal(data['channels'], CHANNELS):
                raise ValueError('Unexpected finger channels')
        if (self.weights.shape != (4,) or not np.isfinite(self.weights).all()
                or not np.isfinite(self.intercept)):
            raise ValueError('Invalid wrist estimator')

    def estimate(self, target, measured):
        """Estimate vertical reaction in N; meaningful only with closed fingers."""
        target = np.asarray(target)
        measured = np.asarray(measured)
        if (target.shape != measured.shape or target.shape[-1] != 7
                or not np.isfinite(target).all() or not np.isfinite(measured).all()):
            raise ValueError('Expected seven finite finger target/encoder pairs')
        error = (target-measured)[..., CHANNELS] * 1000
        estimate = error @ self.weights + self.intercept
        return np.where(target[..., 1] > .125, np.maximum(0., estimate), 0.)

    def fraction(self, target, measured):
        # Allow normal support, progressively back off only near high loads.
        return float(np.clip((self.estimate(target, measured) - 7.)/4., 0., 1.))


def samples(path):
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


def fit(destination):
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


def evaluate(path, predictor):
    target, measured, force = samples(path)
    closed = target[:, 1] > .125
    if not closed.any():
        raise ValueError('No closed grip')
    measured_force = force[closed]
    error = (target[closed, 0] - measured[closed, 0])*1000
    estimated = predictor.estimate(target, measured)[closed]
    peak = measured_force.argmax()
    over = measured_force > 12.
    return dict(file=path.name, train=path.name in TRAIN, samples=int(closed.sum()),
                mae_N=float(np.abs(estimated-measured_force).mean()),
                max_error_N=float(np.abs(estimated-measured_force).max()),
                true_peak_N=float(measured_force[peak]), estimated_at_peak_N=float(estimated[peak]),
                old_demand_at_peak=float(np.clip((error[peak]-3.)/4., 0., 1.)),
                new_demand_at_peak=float(np.clip((estimated[peak]-7.)/4., 0., 1.)),
                false_relief=int(((estimated > 7.) & (measured_force < 1.)).sum()),
                overloads=int(over.sum()), missed_overloads=int((over & (estimated <= 7.)).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true', help='Fit once from the two fixed training logs')
    parser.add_argument('--model', type=Path, default=CHECKPOINT)
    parser.add_argument('--test-dir', type=Path, default=NIGHT / 'warp_9741')
    parser.add_argument('--report', type=Path, default=NIGHT / 'wrist_observer.json')
    args = parser.parse_args()
    if args.fit:
        fit(args.model)
    observer = WristObserver(args.model)
    paths = [NIGHT / name for name in TRAIN] + sorted(args.test_dir.glob('*.npz'))
    results = [evaluate(path, observer) for path in paths if path.with_suffix('.json').exists() or path.name in TRAIN]
    for r in results:
        print(r['file'], 'train' if r['train'] else 'diagnostic',
              f"MAE {r['mae_N']:.3f} N, peak {r['true_peak_N']:.2f} N, prediction {r['estimated_at_peak_N']:.2f} N")
    args.report.write_text(json.dumps(results, indent=2, allow_nan=False))
