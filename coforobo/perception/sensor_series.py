"""Paired physical stress tests for the original and augmented detector-free actors.

Every sensor transformation runs on the full binocular image after rendering.
The camera noise is indexed by exposure time, independently of policy actions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from coforobo.night.night_pairs import comparison, groups
from coforobo.night.night_shift import NIGHT, ROOT, atomic, stamp, verify

BASE = 'stream_v1'
PROFILES = ('clean', 'combined')


def noise_key(seed, index, suite):
    return [seed, index, 1 if suite == 'push' else 0, 4893]


def camera(profile, key):
    import numpy as np
    from coforobo.perception.sensor_stress import corrupt

    def apply(pair, ms):
        return corrupt(pair, profile, np.random.default_rng([*key, ms]))
    return apply


def jobs(candidate, seed, count, only=None, *, reference=BASE):
    # Alternate methods first, interleave scenes before advancing the index.
    for i in range(count):
        for suite in ('push', 'stationary'):
            for profile in PROFILES:
                for method in (reference, candidate):
                    if only is not None and only != method:
                        continue
                    yield method, suite, seed, i, profile


def name(method, suite, seed, index, profile):
    return f'{method}_{profile}_{suite}_{seed}_{index:02d}'


def checkpoint_sha(method):
    with (NIGHT / (method+'.pt')).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def single(method, suite, seed, index, profile):
    import torch
    import cv2
    from coforobo.night.night_trial import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    key = noise_key(seed, index, suite)
    row = evaluate(method, seed, index, suite, camera_filter=camera(profile, key))
    row.update(profile=profile, key=key, checkpoint=checkpoint_sha(method))
    return row


def summary(rows, candidate, reference=BASE):
    metrics = {}
    for profile in PROFILES:
        selection = {k: v for k, v in rows.items() if v['profile'] == profile}
        if selection:
            verify(selection)
        index = groups(selection)
        metrics[profile] = {}
        for suite in ('push', 'stationary'):
            left, right = index[reference, suite], index[candidate, suite]
            metrics[profile][suite] = comparison(left, right)
            metrics[profile][suite]['base_active'] = sum(left[k].get('stream_active_ms') is not None
                                                         for k in left.keys() & right.keys())
    return metrics


def reuse_base(directory, source, seed, count):
    """Reference completed controls in place, never duplicate them as new runs."""
    if directory == source or source.parent != directory.parent:
        raise ValueError('Expected another study directory in the same workspace')
    for job in jobs('unused', seed, count, only=BASE):
        filename = name(*job)+'.json'
        if (directory / filename).exists() or not (source / filename).is_file():
            raise ValueError(f'Cannot uniquely reuse {filename}')
    marker = directory / 'baseline.txt'
    if marker.exists() and marker.read_text().strip() != source.name:
        raise ValueError('Study already bound to another baseline')
    atomic(marker, source.name+'\n')


def baseline_directory(directory):
    marker = directory / 'baseline.txt'
    if not marker.exists():
        return directory
    name = marker.read_text().strip()
    if Path(name).name != name or not name.startswith('sensors_stream_'):
        raise ValueError('Invalid baseline reference')
    source = directory.parent / name
    if not source.is_dir() or source == directory:
        raise ValueError('Missing or circular baseline reference')
    return source


def load_results(directory, candidate, seed, count, complete=False, reference=BASE):
    baseline = baseline_directory(directory)
    binding = directory / 'reference.txt'
    expected = binding.read_text().strip() if binding.exists() else BASE
    if reference != expected:
        raise ValueError(f'Expected reference {expected}, not {reference}')
    rows = {}
    hashes = {}
    for job in jobs(candidate, seed, count, reference=reference):
        stem = name(*job)
        source = baseline if job[0] == reference else directory
        path = source / (stem + '.json')
        if not path.exists():
            if complete:
                raise RuntimeError(f'No result for {stem}')
            continue
        row = json.loads(path.read_text())
        data = tuple(row[k] for k in ('method', 'suite', 'seed', 'index', 'profile'))
        if data != job or row['key'] != noise_key(seed, row['index'], row['suite']):
            raise ValueError(f'Wrong test condition: {stem}')
        if row['method'] not in hashes:
            hashes[row['method']] = checkpoint_sha(row['method'])
        if row['checkpoint'] != hashes[row['method']]:
            raise ValueError(f'Checkpoint changed: {stem}')
        rows[stem] = row
    return rows, baseline


def report(directory, candidate, seed, count, complete=False, reference=BASE):
    rows, baseline = load_results(directory, candidate, seed, count, complete, reference)
    if not rows:
        raise ValueError('No stress results')
    # Validate that profile changes affect only sensor readings, not the reset.
    verify(rows)
    metrics = summary(rows, candidate, reference)
    table = ['# Устойчивость к качеству стереоизображения', '',
             f'Сравниваются `{reference}` и `{candidate}`. Seed {seed}. В отчёте только завершённые пары.', '',
             'Искажённые кадры: яркость ×0,9, независимый шум RGB σ=2/255, затем JPEG 95. '
             'Вся стереопара проходит преобразование при каждой съёмке, до обработки обеими моделями.', '',
             '| RGB | Сцена | База | Кандидат | Исправлено | Ухудшено | Коррекции: база / кандидат | До толчка |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for profile, suites in metrics.items():
        for suite, score in suites.items():
            total = score['pairs']
            label = 'толчок' if suite == 'push' else 'покой'
            if total:
                table.append(f"| {profile} | {label} | {score['baseline_pass']}/{total} | "
                             f"{score['candidate_pass']}/{total} | {score['improved']} | {score['regressed']} | "
                             f"{score['base_active']} / {score['active']} | {score['early'] if suite == 'push' else '—'} |")
    table += ['', f'Сохранено {len(rows)} из {count*8} попыток. Полный цикл MuJoCo, без повторного захвата.', '']
    if baseline != directory:
        table += [f'Контрольные прогоны взяты из [первой серии](../{baseline.name}/REPORT.md). '
                  'Они не повторялись и не считаются дополнительными испытаниями.', '']
    atomic(directory / 'summary.json', json.dumps(metrics, indent=2, allow_nan=False))
    atomic(directory / 'REPORT.md', '\n'.join(table))
    print('\n'.join(table[6:]))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', default='stream_aug1')
    parser.add_argument('--reference', default=BASE, help='Baseline checkpoint for a new study')
    parser.add_argument('--seed', type=int, default=6317)
    parser.add_argument('--count', type=int, default=6, help='Number per suite, method and profile')
    parser.add_argument('--only', choices=['base', 'candidate'])
    parser.add_argument('--reuse-base', metavar='OTHER_CANDIDATE',
                        help='Use completed control rows of a study on the exact same seed')
    parser.add_argument('--until', type=int)
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Require the full test matrix')
    parser.add_argument('--trial', nargs=5, metavar=('METHOD', 'SUITE', 'SEED', 'INDEX', 'PROFILE'))
    args = parser.parse_args()
    if args.trial:
        method, suite, seed, index, profile = args.trial
        print(json.dumps(single(method, suite, int(seed), int(index), profile), allow_nan=False))
        return
    if (args.candidate == args.reference or not 1 <= args.count <= 12 or
            any(not m.startswith('stream_') or m != Path(m).name for m in (args.candidate, args.reference))):
        parser.error('Expected new stream_* method and count 1–12')
    directory = NIGHT / f'sensors_{args.candidate}_{args.seed}'
    directory.mkdir(exist_ok=True, parents=True)
    marker = directory / 'reference.txt'
    if not (args.verify or args.report):
        if marker.exists() and marker.read_text().strip() != args.reference:
            parser.error('This study already has a different reference')
        if args.reference != BASE and not marker.exists():
            if args.reuse_base or any(directory.iterdir()):
                parser.error('Non-default references need a fresh study directory')
            atomic(marker, args.reference+'\n')
    if args.reuse_base:
        if args.reference != BASE:
            parser.error('Shared controls are only supported with the default reference')
        if not args.reuse_base.startswith('stream_') or Path(args.reuse_base).name != args.reuse_base:
            parser.error('Invalid comparison study name')
        reuse_base(directory, NIGHT / f'sensors_{args.reuse_base}_{args.seed}', args.seed, args.count)
    if not (args.verify or args.report):
        only = {'base': args.reference, 'candidate': args.candidate, None: None}[args.only]
        if baseline_directory(directory) != directory:
            if only == BASE:
                parser.error('Study already references existing control runs')
            only = args.candidate
        for job in jobs(args.candidate, args.seed, args.count, only, reference=args.reference):
            if ((args.until and time.time() > args.until-300) or (NIGHT / 'STOP').exists()
                    or (directory / 'STOP').exists()):
                break
            stem = name(*job)
            path = directory / (stem + '.json')
            if path.exists():
                continue
            print(stamp(time.time()), 'start', stem, flush=True)
            command = [sys.executable, '-u', '-m', 'coforobo.perception.sensor_series', '--trial', *map(str, job)]
            trial = subprocess.run(command, cwd=ROOT, timeout=300, stdout=subprocess.PIPE, text=True, check=True)
            row = json.loads(trial.stdout.strip().splitlines()[-1])
            atomic(path, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), row.get('failure', 'pass'), flush=True)
    report(directory, args.candidate, args.seed, args.count, complete=args.verify, reference=args.reference)


if __name__ == '__main__':
    main()
