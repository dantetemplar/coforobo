"""Summarize matched physical trials. Incomplete pairs never enter comparative rates."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from statistics import median

from coforobo.night.night_shift import NIGHT, atomic, records, verify


def passed(row):
    return 'failure' not in row and row.get('dose') == 1


def groups(data):
    result = defaultdict(dict)
    for key, row in data.items():
        suite, method = row['suite'], row['method']
        case = (row['seed'], row['index'])
        if suite not in ('push', 'stationary') or not 0 <= case[1] < 12:
            raise ValueError(f'Bad suite or index in {key}')
        if case in result[method, suite]:
            raise ValueError(f'Duplicate case {case} in {method}/{suite}')
        if not (len(row['scene']) == 5 and all(isfinite(x) for x in row['scene'])):
            raise ValueError(f'Bad reset in {key}')
        push = row['push']
        if suite == 'push':
            if not (push and len(push) == 3 and all(isfinite(x) for x in push)
                    and 1200 < push[0] < 3200 and (push[1] or push[2])):
                raise ValueError(f'Bad push in {key}')
        elif push is not None:
            raise ValueError(f'Unexpected disturbance in {key}')
        result[method, suite][case] = row
    return result


def comparison(left, right):
    pairs = sorted(set(left) & set(right))
    counts = Counter()
    latencies, displacements, failures = [], [], []
    for case in pairs:
        a, b = left[case], right[case]
        if a['scene'] != b['scene'] or a['push'] != b['push']:
            raise ValueError(f'Different physical conditions for {case}')
        counts[passed(a), passed(b)] += 1
        activation = b.get('stream_active_ms')
        if activation is not None:
            counts['active'] += 1
            if b['push'] is not None:
                lag = activation - b['push'][0]
                if lag < 0:
                    counts['early'] += 1
                else:
                    latencies.append(lag)
        if 'shift_mm' in b:
            displacements.append(b['shift_mm'])
        if not passed(b):
            failures.append({'seed': case[0], 'index': case[1], 'reason': b.get('failure', 'Incomplete dose')})
    return dict(pairs=len(pairs), baseline_only=len(left)-len(pairs), candidate_only=len(right)-len(pairs),
                both_pass=counts[True, True], both_fail=counts[False, False],
                improved=counts[False, True], regressed=counts[True, False],
                baseline_pass=counts[True, True]+counts[True, False],
                candidate_pass=counts[True, True]+counts[False, True],
                active=counts['active'], early=counts['early'],
                median_delay_ms=median(latencies) if latencies else None,
                shift_range_mm=[min(displacements), max(displacements)] if displacements else None,
                failures=failures, cases=pairs)


def paired(data, baseline='dino'):
    index = groups(data)
    return {method: {suite: comparison(index[baseline, suite], index[method, suite])
                     for suite in ('push', 'stationary')}
            for method in sorted({m for m, _ in index} - {baseline})}


def markdown(table, baseline='dino'):
    lines = ['# Парные испытания в MuJoCo', '',
             f'База: `{baseline}`. В каждой паре совпадают начальная сцена, время и сила толчка. '
             'Успех — полный цикл с проверкой контактов, дозы и неподвижности, не только подъём.', '',
             '| Политика | Условие | База | Политика | Исправлено | Ухудшено | '
             'Сработала коррекция | Медиана задержки |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    notes, failures = [], []
    for method, suites in table.items():
        for suite, metrics in suites.items():
            n = metrics['pairs']
            label = 'толчок' if suite == 'push' else 'без толчка'
            ms = metrics['median_delay_ms']
            delay = f'{ms:g} мс' if ms is not None else '—'
            if n:
                lines.append(f"| {method} | {label} | {metrics['baseline_pass']}/{n} | "
                             f"{metrics['candidate_pass']}/{n} | {metrics['improved']} | "
                             f"{metrics['regressed']} | {metrics['active']}/{n} | {delay} |")
            notes.append(f"- {method}, {label}: вне пар — {metrics['baseline_only']} запусков базы, "
                         f"{metrics['candidate_only']} новой политики. До толчка: {metrics['early']} активаций.")
            for row in metrics['failures']:
                failures.append(f"- {method}, {label}, {row['seed']}/{row['index']}: {row['reason']}")
    lines += ['', 'Исправлено = базовая политика не справилась, новая завершила цикл. '
              'Ухудшено = наоборот. Медиана учитывает только активации после начала толчка. '
              'Число срабатываний само по себе не доказывает успех захвата.', '', *notes,
              '', '## Отказы кандидатов в парных испытаниях', '', *(failures or ['Нет зарегистрированных.']),
              '', '[Машиночитаемые результаты](paired.json) · [Все попытки](trials/)', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require', help='Require paired records in each suite for this method')
    args = parser.parse_args()
    data = records()
    verify(data)
    table = paired(data)
    if args.require and (args.require not in table or
                         any(not r['pairs'] for r in table[args.require].values())):
        raise SystemExit('Missing complete pairs in one or both suites')
    atomic(NIGHT / 'paired.json', json.dumps(table, indent=2, allow_nan=False))
    atomic(NIGHT / 'PAIRED.md', markdown(table))
    for name, suites in table.items():
        for suite, metrics in suites.items():
            print(name, suite, metrics['baseline_pass'], '->', metrics['candidate_pass'], '/', metrics['pairs'])
