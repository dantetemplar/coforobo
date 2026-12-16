"""Check the matched ablation and the three preselected live validation prefixes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.student.split import representatives

ROOT = Path('out/student07')
OLD = Path('out/student03/learn')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root=ROOT, old=OLD):
    plan = json.loads(Path(__file__).with_name('split01.json').read_text())
    report = json.loads((root/'bc.json').read_text())
    sha = digest(root/'bc.pt')
    matched = json.loads((old/'matched.json').read_text())
    control = json.loads((old/'matched_intervention.json').read_text())
    if report['sha256']!=sha or control['checkpoint']!=digest(old/'matched.pt'):
        raise ValueError('Checkpoint mismatch')
    names = list(representatives(plan['val']))
    if (report['names']!=matched['names'] or report['names']['val']!=names
            or control['names']!=sorted(names) or len(names)!=9 or report['train_count']!=22678):
        raise ValueError('Incomparable partitions')
    v = report['validation']
    baseline = control['interventions_mrad']['scene_image']['common']
    if v['n']!=control['common_length']*len(names) or v['mae100']!=min(r['mae100'] for r in report['history']):
        raise ValueError('Invalid validation selection')
    folder = root/'val_8500'
    expected = names[:3]
    if set(expected)!={p.stem for p in folder.glob('*.json')}:
        raise ValueError('Expected exactly three validation prefixes')
    checks = []
    for name in expected:
        row = json.loads((folder/(name+'.json')).read_text())
        if (row['name']!=name or row['seed']!=plan['val'][name]['seed'] or row['limit']!=8500
                or row['sha256']!=sha or not 0<row['elapsed_ms']<=8500 or row['physical']
                or row['left_drift_mrad']['0']!=0. or row['audit']['physical']):
            raise ValueError('Unexpected physical prefix')
        checks.append({k:row[k] for k in ('seed','elapsed_ms','failure','picked','max_lift_mm','left_drift_mrad')})
    return dict(sha256=sha,matched=baseline,validation=v,relative_mae_reduction=1-v['mae100']/baseline['base'],
                visual_change_ratio=v['change']/baseline['change'],prefixes=checks)


def compare(root=ROOT,variant='flat'):
    """Use identical seeds, horizon and decision counts, not best-of runs."""
    if variant not in ('flat','first','direct'):
        raise ValueError('Unknown ablation')
    paired = json.loads((root/variant/'paired.json').read_text())
    rows = {}
    for key,folder in [('stereopatch',root),(variant,root/variant)]:
        run = summarize(folder)
        meta = json.loads((folder/'bc.json').read_text())
        detail = paired[key]
        if (detail['sha256']!=run['sha256'] or detail['n']!=run['validation']['n']
                or [r['epoch'] for r in meta['history']]!=list(range(4,37,4))):
            raise ValueError('Mismatched paired run')
        rows[key] = dict(parameters=meta['parameters'],offline=run['validation'],
                         paired_cpu=detail,physical=run['prefixes'])
    if variant=='first' and (paired[variant]['live_change']!=0. or paired[variant]['fused_rmse'] is not None):
        raise ValueError('First-frame control is using current images')
    if rows['stereopatch']['paired_cpu']['sha256']==rows[variant]['paired_cpu']['sha256']:
        raise ValueError('Identical checkpoints')
    return rows


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--variant',choices=['flat','first','direct'],default='flat')
    args = parser.parse_args()
    print(json.dumps(compare(variant=args.variant) if args.compare else summarize(),indent=2,allow_nan=False))
