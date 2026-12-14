"""Read-only checks for the overnight H2 evidence. No downloads or trial generation.

Use --live during collection. Once workers have stopped, refresh the report
and use --seal once to record SHA-256 values. A normal invocation requires
those files and the reported trial set to be unchanged.
"""
import argparse
import hashlib
import json

import av
import numpy as np

from coforobo.night.audit_stream import audit, require
from coforobo.night.force_audit import ForceTrace
from coforobo.night.audit_warp import check, compare, load
from coforobo.night.morning import handoff
from coforobo.night.night_pairs import markdown, paired
from coforobo.night.night_report import html
from coforobo.night.night_shift import NIGHT, ROOT, atomic, records
from coforobo.night.night_summary import read_json, snapshot
from coforobo.night.warp_series import assess

RECEIPT = NIGHT / 'checksums.json'
VIDEOS = {'stream': (1600, 900, 780), 'early': (1600, 900, 780), 'warp_compliant_1': (1600, 960, 700),
          'warp_stream_v1': (1600, 960, 700)}


def evidence():
    # Explicit project paths only. No credentials, environment or machine logs.
    paths = [ROOT / name for name in ('Makefile', 'README.md', 'pyproject.toml', 'uv.lock',
                                      'wbc/pyproject.toml', 'wbc/uv.lock', 'accel/pyproject.toml', 'accel/uv.lock',
                                      'data/dino/dinov2_vits14_pretrain.pth',
                                      'out/pickup.xml', 'out/wbc_pickup_h2.xml', 'out/wbc_holder.xml',
                                      'out/wbc_station.xml', 'out/dino_chunks.pt', 'out/dino_history.npy',
                                      'out/policy_referee.npz', 'out/dino_run.npz',
                                      'wbc/data/h2pickup/pickup/npz/pickup.npz')]
    for mask in ('coforobo/**/*.py', 'wbc/src/coforobo_wbc/*.py', 'wbc/tests/*.py'):
        paths.extend(ROOT.glob(mask))
    for mask in ('*.pt', '*.mp4', '*.jpg', '*.png', 'demo*.npz', 'warp*.npz', 'wrist*.npz',
                 'index.html', 'results.json', 'MORNING.md', 'PAIRED.md', 'paired.json', '*audit*.json', '*latency*.json',
                 'warp_reconstruction.json', 'guard.log', 'guard_probe.npz', 'guard_views.npz',
                 'stream*.json', 'tracks_33*.npz', 'trials/*.json', 'sensors_*/*.json', 'sensors_*/baseline.txt', 'sensors_*/reference.txt',
                 'ablation_*/*.json', 'ablation_*/*.npz', 'warp_*/*.npz', 'warp_*/*.json', 'warp_*/*.log',
                 'observer_*/*.npz', 'observer_*/*.json', 'observer_*/*.log', 'servo_8893/*.json',
                 'repeat_66742/*.json', 'repeat_66742/*.npz',
                 'dual_55882/*.npz', 'dual_55882/*.json', 'dual_66742/*.npz', 'dual_66742/*.json',
                 'lead_9741/*.npz', 'lead_9741/*.json', 'transfer_9741/*.npz', 'transfer_9741/*.json',
                 'delay_79533/*.json', 'edge_68432/*.json', 'edge_48100/*.json',
                 'guard_9741/*.npz', 'guard_9741/*.log', 'guard_9741/*.json'):
        paths.extend(NIGHT.glob(mask))
    result = {}
    for p in sorted(set(paths)):
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT), f'Invalid path {p}')
        with p.open('rb') as f:
            result[str(p.relative_to(ROOT))] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def compare_receipt(old, current):
    changed = sorted(name for name in set(old) | set(current) if old.get(name) != current.get(name))
    require(not changed, f'Changed, missing or new evidence: {changed[:8]}')


def videos():
    for stem, expected in VIDEOS.items():
        with av.open(str(NIGHT / (stem + '.mp4'))) as container:
            stream = container.streams.video[0]
            require(stream.codec_context.name == 'h264' and stream.average_rate == 25, f'Codec or FPS: {stem}')
            stream.codec_context.thread_count = 1
            frames = sum(1 for _ in container.decode(stream))
            codec = stream.codec_context
            require((codec.width, codec.height, frames) == expected, f'Unexpected media shape: {stem}')
    print('Decoded all frames:', ', '.join(VIDEOS))


def warp():
    for name in ('warp_compliant_1', 'warp_stream_v1'):
        log = load(NIGHT / f'{name}.npz')
        metrics = check(log)
        if name == 'warp_compliant_1':
            metrics['comparison'] = compare(load(NIGHT / 'warp_full_baseline.npz'), log)
            saved = NIGHT / 'warp_audit.json'
        else:
            saved = NIGHT / 'warp_stream_audit.json'
        require(metrics == read_json(saved), f'Warp audit mismatch for {name}')
    checked = 0
    for directory in (NIGHT / 'warp_9741', NIGHT / 'observer_9741'):
        for path in directory.glob('*.json'):
            row = read_json(path)
            require(not row.get('execution_error'), f'Unexpected error: {path.name}')
            archive = path.with_suffix('.npz')
            if archive.is_file():
                verified = assess(row, archive)
                require(verified['success'] == row['success'], f'Score disagrees: {path.name}')
                for field in ('metrics', 'limits'):
                    require(verified.get(field) == row.get(field), f'Incorrect {field} in {path.name}')
            else:
                require(not row['success'] and path.with_suffix('.log').exists(), f'Missing archive: {path.name}')
                require(row['failure'] in path.with_suffix('.log').read_text(), 'Missing refusal evidence')
            checked += 1
    require(checked > 0, 'No Warp trial records')
    print(f'Warp: 2 demonstration audits + {checked} independent outcome checks')


def validate_reset(row, scene, impulse):
    """Use regenerated conditions, not just agreement among possibly stale files."""
    np.testing.assert_array_equal(scene, row['scene'])
    if 'push' in row:
        require(impulse == row['push'], 'Wrong trial impulse')
    elif 'disturbance' in row:
        require(impulse == row['disturbance'], 'Wrong Warp impulse')
    else:
        raise ValueError('Missing perturbation record')


def trial_conditions(live):
    from coforobo.night.night_trial import condition
    from coforobo.policies.stream_ablation import verify as verify_ablation
    trials = records()
    cache = {}
    for stem, row in trials.items():
        key = (row['seed'], row['index'], row['suite'])
        require(stem == f"{row['method']}-{row['suite']}-{row['seed']}-{row['index']:02d}", 'Trial name mismatch')
        if key not in cache:
            cache[key] = condition(*key)
        scene, impulse = cache[key]
        validate_reset(row, scene, impulse)
    ablations = verify_ablation(NIGHT / 'ablation_stream_v1_4287')
    require(len(ablations) == 6, 'Incomplete ablation study')
    for i, row in enumerate(ablations):
        scene, push = condition(4287, i, 'push')
        np.testing.assert_array_equal(scene, row['scene'])
        require(push == row['live']['push'], 'Wrong ablation reset')
    print('Verified reset distribution and stored GRU interventions')
    from coforobo.night.delay_series import SEED, timing
    from coforobo.night.warp_series import cases, name
    from coforobo.night.servo_series import report as servo_report
    from coforobo.perception.sensor_series import load_results
    expected = {name(job): job for job in cases(9741, 6)}
    for directory in (NIGHT / 'warp_9741', NIGHT / 'observer_9741'):
        paths = sorted(directory.glob('*.json'))
        if not live:
            required = {stem for stem, job in expected.items()
                        if directory.name == 'warp_9741' or job['method'] == 'stream_v1'}
            require({p.stem for p in paths} == required, f'Incomplete Warp series: {directory.name}')
        for path in paths:
            job = expected[path.stem]
            row = read_json(path)
            require(bool(row.get('observer')) == directory.name.startswith('observer_'), 'Wrong observer flag')
            require((row['seed'], row['index'], row['method']) == (job['seed'], job['index'], job['method']),
                    'Wrong Warp job identity')
            validate_reset(row, job['scene'], job['disturbance'])
    servo_report(complete=not live)
    for path in (NIGHT / 'servo_8893').glob('*.json'):
        row = read_json(path)
        validate_reset(row, *condition(row['seed'], row['index'], row['suite']))
    for candidate, reference, seed, count in (
        ('stream_aug1', 'stream_v1', 6317, 6), ('stream_aug2', 'stream_v1', 6317, 6),
        ('stream_aug2', 'stream_v1', 8449, 4), ('stream_aug3', 'stream_aug2', 6557, 4),
    ):
        directory = NIGHT / f'sensors_{candidate}_{seed}'
        if live and not directory.exists():
            continue
        rows, _ = load_results(directory, candidate, seed, count, complete=not live, reference=reference)
        for row in rows.values():
            key = (seed, row['index'], row['suite'])
            if key not in cache:
                cache[key] = condition(*key)
            validate_reset(row, *cache[key])
    for path in (NIGHT / f'delay_{SEED}').glob('*.json'):
        row = read_json(path)
        scene, impulse = condition(SEED, row['index'], 'push')
        validate_reset(row, scene, timing(impulse, row['suite'] == 'late', row['index']))
    from coforobo.night.edge_series import SYNC, read_study as edge_study
    edge_study(complete=not live, regenerate=True)
    edge_study(SYNC, complete=not live, regenerate=True)
    from coforobo.night.dual_load import report as dual_report
    dual_report(complete=not live, regenerate=True)
    dual_report(complete=not live, regenerate=True, early=True)
    print('Verified WBC, sensor, servo, delay and dual-load reset parameters')


def check_force_audit(path, method=None):
    forces = ForceTrace()
    result = audit(path, method, forces=forces)
    summary = forces.summary()
    require(summary == read_json(NIGHT / 'force_audit.json')[path.stem], 'Force audit mismatch')
    print(path.stem, 'fork peak (normal / mean vector):', summary['fork']['normal_peak_N'],
          summary['fork']['vector_20ms_peak_N'], 'N; above 12 N for', summary['fork']['over_limit_ms'], 'ms')
    return result


def cuda_trial():
    """Replay the CUDA demo physics without requiring a GPU on the verification host."""
    path = NIGHT / 'demo_cuda.npz'
    with np.load(path, allow_pickle=False) as gpu, np.load(NIGHT / 'demo_v1.npz', allow_pickle=False) as cpu:
        require(bool(gpu['cuda_graph']), 'CUDA graph not recorded')
        for field in ('truth', 'disturbance', 'image_ms', 'stream_active', 'stream_locked'):
            np.testing.assert_array_equal(gpu[field], cpu[field], err_msg=field)
        np.testing.assert_array_equal(gpu['attention'].argmax(1), cpu['attention'].argmax(1))
    result = check_force_audit(path)
    recorded = read_json(NIGHT / 'audit_cuda.json')
    require(recorded.pop('actor_replay') == 'stream_v1' and 0 <= recorded.pop('motor_command_max_error') < 1e-5,
            'Missing GPU actor replay result')
    require(result == recorded, 'CUDA demonstration physics mismatch')
    print('CUDA demo: verified physics, reset, decisions and gates (GPU actor replay archived)')


def verify_crossover():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import torch
    from coforobo.night.guard_drift import inputs, run
    threads = torch.get_num_threads()
    try:
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'controls.npz'
            run(inputs(), NIGHT / 'guard_views.npz', output)
            saved = load(NIGHT / 'guard_probe.npz')
            rebuilt = load(output)
            for key in ('image_ms', 'renderer', 'sources'):
                np.testing.assert_array_equal(saved[key], rebuilt[key])
            np.testing.assert_allclose(saved['controls'], rebuilt['controls'], atol=1e-6, rtol=0.)
    finally:
        torch.set_num_threads(threads)
    print('Replayed 8 offline combinations of paired encoder, DINO and GRU observations')


def verify_report(live):
    previous = read_json(NIGHT / 'results.json')
    require(html(previous) == (NIGHT / 'index.html').read_text(), 'HTML and JSON disagree')
    require(handoff(previous) == (NIGHT / 'MORNING.md').read_text(), 'Morning report and JSON disagree')
    current = snapshot(publish_pairs=False)
    guard = current['guard']
    require([r['command_match'] for r in guard] == [True, False], 'Guard drift result changed')
    print('Guard diagnostics: early refusal and control lift verified; archived GRU drift FAILED (<1 mrad):',
          guard[1]['max_action_difference_rad']*1000, 'mrad')
    if not live:
        pairs = paired(records())
        require(markdown(pairs) == (NIGHT / 'PAIRED.md').read_text(), 'Stale paired report')
        require(json.loads(json.dumps(pairs, allow_nan=False)) == read_json(NIGHT / 'paired.json'), 'Stale pairs')
        require(current['lag']['observed'] == current['lag']['planned'], 'Incomplete delay matrix')
        require(len(current['transfer']) == 18, 'Incomplete matched-condition diagnostic')
        require(len(current['lead']) == 9, 'Incomplete right-arm lead diagnostic')
        current['updated'] = previous['updated']
        # JSON normalizes tuples to arrays. Reject non-finite numbers.
        require(json.loads(json.dumps(current, allow_nan=False)) == previous, 'Stale report: run make night-report')
    for metrics in current['mujoco'].values():
        require(metrics['pairs'] >= 12, 'Missing paired MuJoCo evidence')
    print('Matched MuJoCo cases:', {key: row['pairs'] for key, row in current['mujoco'].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='Allow a growing trial set and no receipt')
    mode.add_argument('--seal', action='store_true', help='Create a new immutable evidence receipt')
    args = parser.parse_args()
    live = args.live
    if args.seal:
        require(not RECEIPT.exists(), 'Preserve the previous receipt separately before resealing')
    before = None if live else evidence()
    if not live and not args.seal:
        compare_receipt(read_json(RECEIPT), before)
        print('SHA-256 receipt:', len(before), 'files')
    verify_report(live)
    warp()
    videos()
    trial_conditions(live)
    result = check_force_audit(NIGHT / 'demo_v1.npz', 'stream_v1')
    recorded = read_json(NIGHT / 'audit_v1.json')
    for key, value in recorded.items():
        if isinstance(value, float):
            np.testing.assert_allclose(result[key], value, atol=1e-6)
        else:
            require(result[key] == value, f'Demo mismatch: {key}')
    print('Motor command error:', result['motor_command_max_error'],
          'physics replay error:', result['replay_max_error'])
    cuda_trial()
    from coforobo.night.audit_early import check as early_audit
    first = early_audit()
    require(first == read_json(NIGHT / 'early_audit.json'), 'Early wrist demonstration replay differs')
    print('Early wrist demo: 28,200 commands, exact physics and both load checks; 1 ms vector peak',
          first['forces']['fork']['vector_1ms_peak_N'], 'N (not the 20 ms score)')
    repeat_dir = NIGHT / 'repeat_66742'
    repeat = early_audit(repeat_dir)
    require(repeat == read_json(repeat_dir / 'audit.json'), 'Independent early demo rerun mismatch')
    from coforobo.night.dual_load import report as dual_report
    pair = dual_report(repeat_dir, early=True, regenerate=True)
    require(pair['observed'] == 2 and [s['dual'] for s in pair['table']] == [0, 1], 'Changed rerun verdicts')
    print('Independent rerun: same dual verdicts; 20 ms peak', repeat['forces']['fork']['vector_20ms_peak_N'])
    verify_crossover()
    from coforobo.policies.reconstruct_warp import reconstruct
    rebuilt = reconstruct(load(NIGHT / 'warp_stream_v1.npz'), load(NIGHT / 'warp_views.npz'))
    previous = read_json(NIGHT / 'warp_reconstruction.json')
    for key in ('images', 'steps', 'method', 'renderer'):
        require(rebuilt[key] == previous[key], f'Warp reconstruction mismatch: {key}')
    print('Reconstructed Warp actor:', rebuilt['steps'], 'steps, max command drift', rebuilt['max_rad'])
    if not live:
        compare_receipt(before, evidence())
    if args.seal:
        atomic(RECEIPT, json.dumps(before, indent=2, sort_keys=True))
        print('Recorded', len(before), 'SHA-256 hashes')
    print('PASS: archived results verified (including documented failures)')


if __name__ == '__main__':
    main()
