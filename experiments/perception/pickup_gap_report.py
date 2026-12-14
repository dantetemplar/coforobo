"""Summarize pickup geometry without treating repeat trials as independent.

Use the first available record in fixed cohort order for a second, one-record
per-seed description. Correlates are offline measurements, not actor features.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_review import load


def representatives(rows):
    seen = {}
    for r in rows:
        seen.setdefault(r['seed'],r)
    return list(seen.values())


def summary(rows):
    if not rows:
        raise ValueError('No observations')
    gap = np.array([r['max_gap_mm'] for r in rows])
    violations = np.array([r['violations'] for r in rows])
    before = np.array([r['before_lift'] for r in rows])
    if np.any((gap>PROTOCOL['max_loaded_gap_mm'])!=(violations>0)) or np.any(before>violations):
        raise ValueError('Inconsistent loaded contact audit')
    fields = {}
    for kind in ('before','onset'):
        for measure in ('tool_in_palm_mm','axis_in_palm'):
            for i,axis in enumerate('xyz'):
                fields[f'{kind}_{measure}_{axis}'] = np.array([r[kind][measure][i] for r in rows])
    fields['index_delay_ms'] = np.array([r['index_delay_ms'] for r in rows],dtype=float)
    groups = {}
    for k,x in fields.items():
        keep = np.isfinite(x)
        if keep.sum()<3 or np.ptp(x[keep])==0 or np.ptp(gap[keep])==0:
            continue
        groups[k] = dict(n=int(keep.sum()),rank=float(spearmanr(x[keep],gap[keep]).statistic),
                         median_bad=float(np.median(x[keep&(violations>0)])) if (keep&(violations>0)).any() else None,
                         median_clean=float(np.median(x[keep&(violations==0)])) if (keep&(violations==0)).any() else None)
    return dict(records=len(rows),seeds=len(set(r['seed'] for r in rows)),
                affected=int((violations>0).sum()),before_lift=int((before>0).sum()),
                after_lift=int((violations>before).sum()),both=int(((before>0)&(violations>before)).sum()),
                bad_ms=int(violations.sum()),worst_ms=int(violations.max()),
                gap_percentiles_mm=np.percentile(gap,[0,50,95,100]).tolist(),descriptive=groups)


def report(source):
    all_rows = load(source)['records']
    rows = [r for r in all_rows if r['measured']]
    seen = representatives(rows)
    if len(set(r['name'] for r in all_rows))!=len(all_rows):
        raise ValueError('Duplicate recording')
    failures = [r for r in rows if r['violations']]
    results = dict(scope='descriptive lower bounds only, not a held-out test',source=digest(source),
                   not_reached=[r['name'] for r in all_rows if not r['measured']],
                   any_version_seeds=sorted(set(r['seed'] for r in failures)),
                   by_record=summary(rows),first_per_seed=summary(seen),selected=[r['name'] for r in seen])
    for k in ('by_record','first_per_seed'):
        result = results[k]
        print(k,{name:v for name,v in result.items() if name!='descriptive'},flush=True)
        print('correlations',[(name,round(v['rank'],3)) for name,v in result['descriptive'].items()],flush=True)
    return results


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    result = report(args.source)
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Different audit summary')
    else:
        save(args.dest,result)
