"""Validate timing summaries against the archived calls, without importing Torch."""
import numpy as np


def summarize(samples, period):
    if not samples or period <= 0 or not np.isfinite(samples).all() or min(samples) < 0:
        raise ValueError('Expected finite timing samples and a positive period')
    return dict(n=len(samples), median_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples, 95)), worst_ms=float(max(samples)),
                over_period=sum(t > period for t in samples))


def checked_profile(data, *, cuda):
    if (data['archive'] != 'demo_v1.npz' or data['decision_ms'] != 100
            or data['torch_threads'] != 1 or data['repeats'] != (5 if cuda else 3)):
        raise ValueError('Unexpected latency protocol')
    counts = dict(dino=24, residual=22, decode=236)
    raw = data['raw_ms']
    if raw.keys() != counts.keys() or any(len(raw[k]) != n*data['repeats'] for k, n in counts.items()):
        raise ValueError('Incomplete latency trace')
    summary = {k: summarize(v, 100) for k, v in raw.items()}
    if summary != data['measured']:
        raise ValueError('Reported latency does not match samples')
    result = dict(measured=summary)
    if cuda:
        reference = summarize(data['cpu_dino_ms'], 100)
        if reference['n'] != counts['dino'] or reference != data['cpu_dino']:
            raise ValueError('Incorrect CPU comparison')
        peak, rms = data['max_action_delta_rad'], data['rms_action_delta_rad']
        if not (0 <= rms <= peak < .01 and rms < .001):
            raise ValueError('Invalid joint command drift')
        result.update(device=data['device'], cpu=reference, peak_rad=peak, rms_rad=rms)
    return result
