"""Fit or evaluate the finger-encoder wrist observer."""
import argparse
import json
from pathlib import Path

from coforobo.control.wrist_observer import CHECKPOINT, NIGHT, TRAIN, WristObserver, evaluate, fit


def main() -> None:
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
    results = [evaluate(path, observer) for path in paths
               if path.with_suffix('.json').exists() or path.name in TRAIN]
    for r in results:
        print(r['file'], 'train' if r['train'] else 'diagnostic',
              f"MAE {r['mae_N']:.3f} N, peak {r['true_peak_N']:.2f} N, "
              f"prediction {r['estimated_at_peak_N']:.2f} N")
    args.report.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
