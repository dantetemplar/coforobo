"""Bounded local benchmark queue. Each isolated trial writes a resumable JSON result."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
NIGHT = ROOT / 'out/night'
TRIALS = NIGHT / 'trials'


def atomic(path, content):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def stamp(epoch):
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec='seconds')


def methods():
    config = NIGHT / 'methods.json'
    names = json.loads(config.read_text()) if config.exists() else ['dino']
    if not isinstance(names, list) or not names or not all(re.fullmatch('[a-z0-9_]+', n) for n in names):
        raise ValueError('Expected a non-empty list of method names')
    return names


def records():
    return {p.stem: json.loads(p.read_text()) for p in TRIALS.glob('*.json')}


def next_job(names, done):
    for batch in range(1000):
        for index in range(12):
            for suite in ('push', 'stationary'):
                for name in names:
                    seed = 7910 + batch
                    key = f'{name}-{suite}-{seed}-{index:02d}'
                    if key not in done:
                        return key, name, suite, seed, index
    raise RuntimeError('Queue exhausted')


def report(data, deadline, status):
    header = ['# Coforobo — ночная проверка H2', '',
              f'Обновлено: {stamp(time.time())}. Граница запуска: {stamp(deadline)}. {status}', '',
              'Физические циклы MuJoCo, без повторных попыток. Для каждой сцены: два изображения с головы и энкодеры. '
              'Смещение — внешняя сила 25 мс после первого обзора. Неудачи включены в знаменатель.', '',
              '| Политика | Сцена | Успех | Доля |', '|---|---|---:|---:|']
    rows = list(data.values())
    for method in sorted({r['method'] for r in rows}):
        for suite in ('push', 'stationary'):
            group = [r for r in rows if r['method'] == method and r['suite'] == suite]
            if not group:
                continue
            n = sum('failure' not in r and r.get('dose') == 1 for r in group)
            label = 'толчок' if suite == 'push' else 'без толчка'
            header.append(f'| {method} | {label} | {n}/{len(group)} | {n/len(group):.1%} |')
    header += ['', '## Причины прерывания', '']
    failures = Counter((r['method'], r['failure'].split(' at ')[0]) for r in rows if 'failure' in r)
    for (name, reason), n in failures.most_common(24):
        header.append(f'- {name}: {reason} — {n}')
    header += ['', '## Артефакты и воспроизведение', '',
               '[Результаты по эпизодам](trials/) · [Прогон WBC-Mjlab](warp_baseline.log)', '',
               'Разные методы сравнивать по одинаковым suite, seed и index. '
               'Данные накапливаются по очереди, число прогонов может различаться.', '',
               'Из корня проекта, пример одного прогона:', '',
               '```sh', 'MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python night_trial.py dino push 7910 0',
               '.venv/bin/python night_shift.py --verify', '```', '']
    atomic(NIGHT / 'REPORT.md', '\n'.join(header))


def verify(data):
    if not data:
        raise RuntimeError('No completed physical trials')
    scenes = {}
    for key, row in data.items():
        case = (row['seed'], row['index'], row['suite'])
        reset = (row['scene'], row['push'])
        if scenes.setdefault(case, reset) != reset:
            raise RuntimeError(f'Unpaired conditions: {key}')
        if 'failure' not in row and not (row['dose'] == 1 and row['lift_mm'] > 95 and
                                         4 <= row['travel_mm'] <= 8 and row['fork_n'] <= 12 and
                                         row['hold_spread_mm'] < 6 and row['elapsed_ms'] == 28199):
            raise RuntimeError(f'Invalid positive result: {key}')
    print(f'Checked {len(data)} records on {len(scenes)} reset conditions, '
          f'{sum("failure" not in r for r in data.values())} completed cycles')


def run(deadline):
    TRIALS.mkdir(parents=True, exist_ok=True)
    done = records()
    errors = 0
    while time.time() < deadline - 120:
        if (NIGHT / 'STOP').exists():
            report(done, deadline, 'Остановлено.')
            return
        if (NIGHT / 'PAUSE').exists():
            time.sleep(10)
            continue
        key, method, suite, seed, index = next_job(methods(), done)
        report(done, deadline, f'Запущен {key}.')
        print(stamp(time.time()), 'start', key, flush=True)
        try:
            cmd = [sys.executable, '-u', '-m', 'coforobo.night.night_trial', method, suite, str(seed), str(index)]
            result = subprocess.run(cmd, cwd=ROOT, timeout=min(360, deadline-time.time()-10),
                                    text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr[-2000:])
            row = json.loads(result.stdout.strip().splitlines()[-1])
            row['finished_at'] = stamp(time.time())
            atomic(TRIALS / f'{key}.json', json.dumps(row, indent=2, allow_nan=False))
            done[key] = row
            errors = 0
            print(row.get('failure', 'pass'), flush=True)
        except (RuntimeError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            errors += 1
            print('execution error', key, exc, flush=True)
            if errors >= 3:
                report(done, deadline, f'Ошибка запуска {key}; см. queue.log.')
                raise
            time.sleep(5)
    report(done, deadline, 'Очередь завершена.')
    verify(done)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--until', type=int, help='Local work deadline as a Unix timestamp')
    group.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if args.verify:
        verify(records())
    else:
        run(args.until)
