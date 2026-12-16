"""Read-only summary. Refuse missing cases, label leakage and partial branches."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from experiments.student.split import representatives


def summarize(root: Path):
    split = Path(__file__).with_name('split01.json')
    parts = json.loads(split.read_text())
    report: dict = {'split_sha256': hashlib.sha256(split.read_bytes()).hexdigest()}

    def read(group, name):
        data = json.loads((root/group/(name+'.json')).read_text())
        if data['name'] != name:
            raise ValueError(f'Wrong episode in {group}/{name}')
        return data

    for part, group in parts.items():
        cache = [read('features',n) for n in group]
        compat = [read('compat',n) for n in group]
        failures: Counter = Counter()
        for row in compat:
            if row.get('rejected'):
                failures[row['rejected']] += 1
            elif not row['physical']['completed']:
                failures[row['physical']['failure']] += 1
        report[part] = dict(seeds=len(list(representatives(group))),episodes=len(group),
                            decisions=sum(row['decisions'] for row in cache),
                            expert_passed=len(group)-sum(failures.values()),expert_failures=dict(failures))
    labels = sorted((root/'labels').glob('*.json'))
    if len(labels) != 8 or any(path.stem not in parts['train'] for path in labels):
        raise ValueError('Expected eight training-only DAgger rollouts')
    rows = [read('labels',p.stem) for p in labels]
    for row in rows:
        if row['accepted'] != sum(q['physical'] and q['stop']-q['tick'] >= 300 for q in row['queries']):
            raise ValueError('Incorrect recovery counts')
    queries = [q for row in rows for q in row['queries']]
    report['recovery'] = dict(queried=len(queries),accepted=sum(row['accepted'] for row in rows),
                              failures=dict(Counter(q['failure'] for q in queries if not q['physical'])))
    offline = json.loads((root/'test.json').read_text())
    for stage in ('bc','dagger'):
        model = json.loads((root/(stage+'.json')).read_text())
        if (model['train_count'] != report['train']['decisions'] or model['validation']['n'] != report['val']['decisions']
                or offline[stage]['n'] != report['test']['decisions']
                or model['corrections'] != (0 if stage=='bc' else report['recovery']['accepted'])):
            raise ValueError('Inconsistent partition or correction count')
        rows = [read(stage+'_test',n) for n in representatives(parts['test'])]
        for row in rows:
            if (row['seed'] != parts['test'][row['name']]['seed'] or row['stage'] != stage
                    or row['physical'] != row['audit']['physical']):
                raise ValueError('Invalid physical comparison')
        report[stage] = dict(sha256=hashlib.sha256((root/(stage+'.pt')).read_bytes()).hexdigest(),
                             epochs=len(model['history']),validation=model['validation'],swapped=model['swapped'],
                             test=offline[stage],physical=sum(r['physical'] for r in rows),n=len(rows),
                             picked=sum(r['picked'] for r in rows),failures=dict(Counter(
                                 r['failure'] for r in rows if not r['physical'])),
                             stop_ms=[r['elapsed_ms'] for r in rows])
    return report


if __name__ == '__main__':
    print(json.dumps(summarize(Path('out/student01')), indent=2, allow_nan=False))
