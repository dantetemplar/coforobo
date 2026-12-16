"""Freeze train/validation/test groups before opening the student arrays."""
import hashlib
import json
from pathlib import Path


def split(rows, export):
    names = {r['episode'] for r in rows}
    ready = {r['episode']: r['frames'] for r in export if r['status'] in ('ok','cached')}
    if len(names) != len(rows) or len(export) != len(rows) or names != ready.keys():
        raise ValueError('Export and physical episode IDs differ or repeat')
    groups = sorted({r['seed'] for r in rows}, key=lambda x: hashlib.sha256(f'bc01/{x}'.encode()).digest())
    if len(groups)<3:
        raise ValueError('Need at least three independent seeds for train/val/test')
    held = max(1,round(.15*len(groups)))
    result = {}
    for key, seeds in [('train',groups[:-2*held]), ('val',groups[-2*held:-held]), ('test',groups[-held:])]:
        result[key] = {}
        for row in sorted(rows, key=lambda r: r['episode']):
            if row['seed'] not in seeds:
                continue
            name = row['episode']
            expected = len(range(row['rgb_lag_ms'],row['samples'],100))
            if not row['physical'] or row['failure'] or ready[name]!=expected:
                raise ValueError(name)
            result[key][name] = dict(seed=row['seed'], frames=ready[name], samples=row['samples'])
    return result


def representatives(group):
    seen = set()
    for name, row in group.items():
        if row['seed'] not in seen:
            yield name
            seen.add(row['seed'])


if __name__ == '__main__':
    from experiments.probes.student_dataset import OUT_ROOT, SOURCE_ROOT
    path = Path('out/contact_rl')/f'{Path(OUT_ROOT).name}_summary.json'
    summary = json.loads(path.read_text())
    if not summary['dataset'] or summary['source_root']!=SOURCE_ROOT or summary['out_root']!=OUT_ROOT:
        raise ValueError('Expected a published default Warp dataset')
    data = split(summary['manifest'],summary['results'])
    for part, group in data.items():
        print(part,len(list(representatives(group))),len(group),sum(r['frames'] for r in group.values()))
    dest = Path(__file__).with_name('split_warp41.json')
    if not dest.exists() or json.loads(dest.read_text())!=data:
        with dest.open('x') as out:
            json.dump(data,out,indent=2)
            out.write('\n')
