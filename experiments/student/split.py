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
    if len(groups) != 61:
        raise ValueError('Unexpected number of seed groups')
    result = {}
    for key, seeds in [('train',groups[:43]), ('val',groups[43:52]), ('test',groups[52:])]:
        result[key] = {}
        for row in sorted(rows, key=lambda r: r['episode']):
            if row['seed'] not in seeds:
                continue
            name = row['episode']
            if not row['physical'] or row['failure'] or ready[name] != (row['samples']+99)//100:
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
    root = Path('out/contact_rl')
    manifest = root/'bare_dataset_single_100_meta/manifest.jsonl'
    data = split([json.loads(s) for s in manifest.read_text().splitlines() if s.strip()],
                 json.loads((root/'bare_sim_depth_warp41_rgbd_av1_summary.json').read_text())['results'])
    for part, group in data.items():
        print(part, len(list(representatives(group))),len(group),sum(r['frames'] for r in group.values()))
    with Path('experiments/student/split01.json').open('x') as out:
        json.dump(data, out, indent=2)
        out.write('\n')
