"""Assemble an auditable snapshot of the overnight runs, without starting simulations."""
from collections import Counter
from datetime import datetime
import json
import re
from statistics import median

import numpy as np

from coforobo.night.delay_series import read_study, SEED as DELAY_SEED
from coforobo.night.dual_load import report as dual_report
from coforobo.night.edge_series import SYNC, read_study as edge_study
from coforobo.policies.grip_guard import replay as grip_replay
from coforobo.night.guard_check import ARCHIVE as GUARD_ARCHIVE, inspect_trials
from coforobo.night.guard_drift import analyze as drift_analysis, inputs as drift_inputs
from coforobo.policies.latency_stats import checked_profile
from coforobo.night.night_pairs import markdown, paired, passed
from coforobo.night.night_shift import NIGHT, atomic, records, verify
from coforobo.perception.sensor_series import load_results, summary
from coforobo.night.servo_series import report as servo_report
from coforobo.policies.solver_transfer import LEAD, diagnostic as transfer_diagnostic


def read_json(path):
    return json.loads(path.read_text())


def camera_trials(candidate, seed, count):
    directory = NIGHT / f'sensors_{candidate}_{seed}'
    reference = 'stream_aug2' if candidate == 'stream_aug3' else 'stream_v1'
    rows, base = load_results(directory, candidate, seed, count, reference=reference)
    if rows:
        verify(rows)
    return dict(candidate=candidate, reference=reference, seed=seed, completed=len(rows), planned=count*8,
                reused_base=directory != base, results=summary(rows, candidate, reference))


def relief_probe(data, observer):
    """Offline demands from the same encoders, NOT simulated alternative motions.

    Compare both unfiltered laws 100 ms before the force peak. The logged action
    at i ends at qpos_before[i+1]. The peak is selected by the offline referee.
    """
    force = data['fork_n']
    if (float(data['dt']) != .02 or len(force) != 1400 or not np.isfinite(force).all()
            or 'wrist_weights' in data or float(data['max_relief_mm']) != 1.):
        raise ValueError('Expected an unmodified streaming wrist trial')
    peak = int(force.argmax())
    at = peak-5
    if at < 0 or force[peak] <= .25:
        return None
    target = data['actions'][at, 24:31].astype(float)
    actual = data['qpos_before'][at+1, 31:38].astype(float)
    return dict(peak_window_start_ms=20*peak, before_N=float(force[at]),
                thumb_demand_mm=float(np.clip(((target[0]-actual[0])-.003)/.004, 0., 1.)),
                observer_demand_mm=observer.fraction(target, actual),
                logged_relief_mm=float(data['relief_mm'][at]))


def warp_evidence(path):
    """Never infer success from a partial console trace; distinguish it from 50 Hz logs."""
    archive = path.with_suffix('.npz')
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as data:
            magnitude = data['fork_n']
            result = dict(observed_steps=len(magnitude), fork_over_ms=int((magnitude > 12.).sum()*20),
                          final_dose=float(data['dose'][-1]), hold_frames=int(data['hold_frames']))
            if 'stream_code' in data and 'wrist_weights' not in data:
                from coforobo.world.wrist_observer import CHECKPOINT, WristObserver
                result['probe'] = relief_probe(data, WristObserver(CHECKPOINT))
            return result
    partial = path.with_suffix('.partial.npz')
    if partial.is_file():
        with np.load(partial, allow_pickle=False) as data:
            if not data['interrupted'].item() or float(data['dt']) != .02:
                raise ValueError(f'Invalid interrupted trial {partial.name}')
            force = data['fork_n']
            if not len(force) or not np.isfinite(force).all():
                raise ValueError(f'Invalid partial force trace {partial.name}')
            over = np.flatnonzero(force > 12.)
            return dict(observed_steps=len(force), partial_peak_N=float(force.max()),
                        first_over_end_ms=int((over[0]+1)*20) if over.size else None,
                        partial_peak_end_ms=int((force.argmax()+1)*20),
                        fork_over_ms=int(over.size*20), last_dose=float(data['dose'][-1]))
    console = path.with_suffix('.log')
    if not console.exists():
        return {}
    readings = re.findall(r'^(\d+\.\d+)s z=[^\n]+?fork=(\d+\.\d+) pad=',
                          console.read_text(errors='replace'), flags=re.MULTILINE)
    if not readings:
        return {}
    return dict(last_print_s=float(readings[-1][0]), sampled_fork_lower_bound=max(float(x[1]) for x in readings))


def warp_results(paths):
    """Count successes on matched resets, including recorded refusals as failures."""
    index = {}
    for path in paths:
        row = read_json(path)
        if row.get('execution_error'):
            raise RuntimeError(f'Infrastructure error in {path}')
        key = (row['seed'], row['index'], row['disturbance'] is not None)
        method = 'observer' if row.get('observer') else row['method']
        group = index.setdefault(key, {})
        if method in group:
            raise ValueError(f'Duplicate {key} {method}')
        if group:
            other = next(iter(group.values()))
            if row['scene'] != other['scene'] or row['disturbance'] != other['disturbance']:
                raise ValueError(f'Different conditions: {key}')
        row['evidence'] = warp_evidence(path)
        archive = path.with_suffix('.partial.npz' if 'partial_peak_N' in row['evidence'] else '.npz')
        if archive.is_file():
            row['evidence']['grip_warning_ms'] = grip_replay(archive)
        if row['success'] and 'partial_peak_N' in row['evidence']:
            raise ValueError('Interrupted rollout marked as completed')
        group[method] = row
    tables = []
    for a, b in [('dino', 'stream_v1'), ('stream_v1', 'observer')]:
        for pushed in (True, False):
            rows = [group for key, group in index.items() if key[-1] == pushed and a in group and b in group]
            if not rows:
                continue
            tables.append(dict(baseline=a, candidate=b, pushed=pushed, pairs=len(rows),
                               base_pass=sum(row[a]['success'] for row in rows),
                               candidate_pass=sum(row[b]['success'] for row in rows),
                               candidate_failures=dict(Counter(row[b]['failure'] for row in rows
                                                              if not row[b]['success']))))
    individual = []
    for (seed, number, pushed), group in sorted(index.items()):
        for method, row in group.items():
            limits = row['metrics']['limits'] if row['success'] else row.get('limits')
            peak = limits['fork_n']['peak'] if limits else None
            individual.append(dict(seed=seed, index=number, pushed=pushed, method=method,
                                   success=row['success'], failure=row.get('failure'), fork_N=peak,
                                   **row['evidence']))
    return dict(records=individual, comparisons=tables)


def ablation_results(paths):
    results = [read_json(p) for p in paths]
    for row in results:
        if row['live']['push'] != row['sham']['push'] or row['control']['push'] is not None:
            raise ValueError('Mismatched GRU ablation resets')
    lags = [r['first_difference_ms']-r['live']['push'][0] for r in results if r['first_difference_ms'] is not None]
    return dict(count=len(results), success={variant: sum('failure' not in row[variant] for row in results)
                                            for variant in ('control', 'live', 'sham')},
                lag_ms=[min(lags), max(lags)] if lags else None)


def matched_breakdown(data, suite, cases):
    """Summarize actual matched outcomes, not binomial confidence for correlated simulations."""
    by_seed = {}
    reasons = {'dino': Counter(), 'stream_v1': Counter()}
    for seed, index in cases:
        trial = by_seed.setdefault(seed, dict(total=0, baseline=0, candidate=0, delays=[], shifts=[]))
        trial['total'] += 1
        for method, field in [('dino', 'baseline'), ('stream_v1', 'candidate')]:
            row = data[f'{method}-{suite}-{seed}-{index:02d}']
            if passed(row):
                trial[field] += 1
            else:
                reasons[method][row['failure'].split(' at ')[0]] += 1
            if method == 'stream_v1' and row.get('push'):
                if 'shift_mm' in row:
                    trial['shifts'].append(row['shift_mm'])
                active = row.get('stream_active_ms')
                if active is not None and active >= row['push'][0]:
                    trial['delays'].append(active-row['push'][0])
    seeds = []
    for seed, trial in sorted(by_seed.items()):
        shifts, delays = trial.pop('shifts'), trial.pop('delays')
        seeds.append(dict(seed=seed, **trial, shifted=len(shifts), activated_after=len(delays),
                          shift_range_mm=[min(shifts), max(shifts)] if shifts else None,
                          delay_ms=median(delays) if delays else None))
    return dict(by_seed=seeds, reasons={m: dict(sorted(c.items())) for m, c in reasons.items()})


def load_margin(trials):
    """Only completed cycles have peaks, never impute zero for failed contacts."""
    accepted = [r for r in trials if passed(r)]
    if not accepted:
        return {}
    worst = max(accepted, key=lambda row: row['fork_n'])
    return dict(observed=len(accepted), median_N=median(row['fork_n'] for row in accepted),
                maximum_N=worst['fork_n'], margin_N=12.-worst['fork_n'],
                within_half_N=sum(row['fork_n'] >= 11.5 for row in accepted),
                closest_case=[worst['seed'], worst['index']])


def snapshot(*, publish_pairs=True):
    if publish_pairs and (NIGHT / 'checksums.json').exists():
        raise FileExistsError('Refusing to refresh the sealed archive. Use make night-verify instead.')
    data = records()
    verify(data)
    pairs = paired(data)
    if publish_pairs:
        atomic(NIGHT / 'paired.json', json.dumps(pairs, indent=2, allow_nan=False))
        atomic(NIGHT / 'PAIRED.md', markdown(pairs))
    main = pairs['stream_v1']
    for suite, score in main.items():
        score.update(matched_breakdown(data, suite, score['cases']))
        active = [data[f'stream_v1-{suite}-{seed}-{i:02d}'] for seed, i in score['cases']]
        score['load_margin'] = load_margin(active)
        ok = [r for r in active if passed(r)]
        if ok:
            score['median_lift_mm'] = median(r['lift_mm'] for r in ok)
            score['max_fork_N'] = max(r['fork_n'] for r in ok)
    sensors = [camera_trials(candidate, seed, count)
               for candidate, seed, count in [('stream_aug1', 6317, 6), ('stream_aug2', 6317, 6),
                                               ('stream_aug2', 8449, 4), ('stream_aug3', 6557, 4)]
               if (NIGHT / f'sensors_{candidate}_{seed}').exists()]
    warp = warp_results([*sorted((NIGHT / 'warp_9741').glob('*.json')),
                         *sorted((NIGHT / 'observer_9741').glob('*.json'))])
    ablation = ablation_results(sorted((NIGHT / 'ablation_stream_v1_4287').glob('*.json')))
    return dict(updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                mujoco=main, warp=warp, sensors=sensors, ablation=ablation, servo=servo_report(),
                lag=read_study(NIGHT / f'delay_{DELAY_SEED}'), edge=edge_study(), sync=edge_study(SYNC),
                guard=inspect_trials(GUARD_ARCHIVE), drift=drift_analysis(drift_inputs(), NIGHT / 'guard_probe.npz'),
                transfer=transfer_diagnostic(), lead=transfer_diagnostic(LEAD, lead=True),
                latency=checked_profile(read_json(NIGHT / 'cpu_latency.json'), cuda=False)['measured'],
                acceleration=[checked_profile(read_json(NIGHT / filename), cuda=True)
                              for filename in ('cuda_latency.json', 'cuda_latency_light.json')],
                cuda_demo=read_json(NIGHT / 'audit_cuda.json'),
                demo_forces=read_json(NIGHT / 'force_audit.json'), dual=dual_report(), early=dual_report(early=True),
                early_demo=read_json(NIGHT / 'early_audit.json'),
                repeat_demo=read_json(NIGHT / 'repeat_66742/audit.json'),
                demo=read_json(NIGHT / 'audit_v1.json'), warp_demo=read_json(NIGHT / 'warp_stream_audit.json'),
                compliance=read_json(NIGHT / 'warp_audit.json')['comparison'])


if __name__ == '__main__':
    result = snapshot()
    atomic(NIGHT / 'results.json', json.dumps(result, indent=2, allow_nan=False))
    print('Snapshot', result['updated'], 'Warp records', len(result['warp']['records']))
