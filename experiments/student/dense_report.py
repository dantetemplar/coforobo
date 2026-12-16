"""Offline receipt checks for the native token student; no access to final seeds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from coforobo.policy.dense_student import ARCHIVE_SCHEMA, SCHEMA, STREAM_SCHEMA, load_dense
from experiments.student.split import representatives

ROOT = Path('out/student08')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root=ROOT,*,offline=False,streaming=False,archive=False):
    shared = root
    if streaming and archive:
        raise ValueError('Choose either 09 or 10')
    if streaming or archive:
        root = root.with_name('student10' if archive else 'student09')
    schema = ARCHIVE_SCHEMA if archive else STREAM_SCHEMA if streaming else SCHEMA
    plan = json.loads(Path(__file__).with_name('split01.json').read_text())
    meta = json.loads((root/'bc.json').read_text())
    sha = digest(root/'bc.pt')
    if sha!=meta['sha256']:
        raise ValueError('Dense checkpoint mismatch')
    names = json.loads((root.parent/'student07'/'bc.json').read_text())['names']
    if len(names['train'])!=38 or names['val']!=list(representatives(plan['val'])):
        raise ValueError('Wrong scene set')
    expected = set(names['train']+names['val'])
    if {p.stem for p in (shared/'cache').glob('*.json')}!=expected:
        raise ValueError('Wrong cache set')
    for key in ('train','val'):
        if set(meta['cache'][key])!=set(names[key]) or set(names[key])-set(plan[key]):
            raise ValueError('Mismatched splits')
        for name in names[key]:
            receipt = json.loads((shared/'cache'/(name+'.json')).read_text())
            origin = root.parent/'student03'/'learn'/'latency'/(name+'.json')
            source = json.loads(origin.read_text())
            if (not source['audit']['physical'] or source['sha256']!=receipt['source'] or receipt['name']!=name
                    or receipt['sha256']!=meta['cache'][key][name] or receipt['shape']!=[96,192,817]):
                raise ValueError('Bad cache receipt')
    checkpoint = torch.load(root/'bc.pt',map_location='cpu',weights_only=True)
    selected = min(meta['history'],key=lambda x:x['mae100'])
    model = load_dense(root/'bc.pt','cpu')
    if (checkpoint['schema']!=schema or checkpoint['epoch']!=selected['epoch'] or meta['train_count']!=3648
            or [r['epoch'] for r in meta['history']]!=list(range(4,37,4)) or meta['validation']['n']!=864
            or meta['parameters']!=sum(p.numel() for p in model.parameters())):
        raise ValueError('Invalid checkpoint selection')
    baselines = json.loads((shared/'baselines.json').read_text())
    if set(baselines)!={'stereopatch','flat','first','direct'}:
        raise ValueError('Missing comparison')
    for key,score in baselines.items():
        folder = root.parent/'student07'
        if key!='stereopatch':
            folder = folder/key
        if score['n']!=864 or digest(folder/'bc.pt')!=score['sha256']:
            raise ValueError('Invalid baseline')
    report = dict(sha256=sha,epoch=selected['epoch'],parameters=meta['parameters'],
                  validation=meta['validation'],baselines=baselines)
    if offline:
        return dict(**report,physical_evaluation='not assessed',prefixes=None)
    folder = root/'val_8500'
    if {p.stem for p in folder.glob('*.json')}!=set(names['val'][:3]):
        raise ValueError('Three prescribed prefixes required')
    checks = []
    for name in names['val'][:3]:
        row = json.loads((folder/(name+'.json')).read_text())
        if (row['seed']!=plan['val'][name]['seed'] or row['name']!=name or row['sha256']!=sha
                or row['limit']!=8500 or not 0<row['elapsed_ms']<=8500 or row['left_drift_mrad']['0']!=0.
                or row['physical'] or row['audit']['physical']):
            raise ValueError('Bad validation prefix')
        checks.append({k:row[k] for k in ('seed','failure','elapsed_ms','picked','max_lift_mm','left_drift_mrad')})
    return dict(**report,physical_evaluation='prefix only',prefixes=checks)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true',help='Check training receipts only, never score rollouts')
    parser.add_argument('--streaming',action='store_true',help='Check the separate 09 actor')
    parser.add_argument('--archive',action='store_true',help='Check the separate 10 actor')
    print(json.dumps(summarize(**vars(parser.parse_args())),indent=2,allow_nan=False))
