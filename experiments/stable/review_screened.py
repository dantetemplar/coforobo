"""Conservative paired development report. Original physical reviews are immutable.

A passed physical score is only a candidate: require the dense steel/basket
check, the broader sampled visual audits, and the independent replay receipt.
This helper is not the final registered evaluation.
"""
import argparse
import math
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.dense_clearance import inspect as dense
from experiments.common.stable_protocol import PROTOCOL
from experiments.common.stable_receipt import verify
from experiments.common.stable_review import load,review


def shell_violation(shell):
    # Use the same loaded-contact limits as stable_receipt. A definite
    # violation is a rejection even if receipt generation has stopped.
    for r in shell['contacts']:
        if r['normal_N']>.5 and (not math.isfinite(r['gap_mm']) or not math.isfinite(r['inside_mm'])
                                 or r['gap_mm']>PROTOCOL['max_loaded_gap_mm']
                                 or r['inside_mm']>PROTOCOL['max_loaded_overlap_mm']):
            return r
    return None


def proximal_violation(folder,entry):
    from experiments.common.proximal_gap import inspect,LINK
    from experiments.common.check_shell import measure
    audit = inspect(folder)
    if entry['hash']!=audit['world'] or entry['samples']!=audit['samples']:
        raise ValueError('Different proximal contact source')
    if audit['violations']:
        # Cross-check the worst loaded gap by independent mesh placement
        # and a fresh MuJoCo dynamics solve at that saved state.
        t = audit['at_ms']
        rows = measure(folder,[t])['contacts']
        peak, = [r for r in rows if r['link']==LINK and r['normal_N']>.5]
        if abs(peak['gap_mm']-audit['max_gap_mm'])>1e-7:
            raise ValueError('Cannot independently verify loaded proximal gap')
        audit['recomputed'] = peak
    return audit


def screen(root,group,*,exposures=False,proximal=False):
    if proximal and not exposures:
        raise ValueError('Proximal check supplements, never replaces, exposure audit')
    plan,record = [root/f'{group}_{suffix}.json' for suffix in ('plan','review')]
    actual = review(root,plan)
    if actual!=load(record):
        raise ValueError('Different physical review')
    spec = load(plan)
    rows = []
    for i,entry in enumerate(actual['records']):
        folder = root/entry['trial']
        row = dict(name=entry['trial'],seed=entry['seed'],physical=entry['success'],
                   accepted=False,pending=False,failure=entry['failure'],world=entry['hash'])
        if entry['success']:
            audit = dense(folder)
            if audit['world']!=entry['hash'] or audit['samples']!=entry['samples']:
                raise ValueError('Different mesh input')
            row['dense'] = audit
            receipt = root/(folder.name+'_receipt.json')
            if audit['hit_count']:
                row['failure'] = 'Visual steel/basket intersection'
            elif (folder/'clearance.json').exists() and load(folder/'clearance.json')['intersections']:
                row['failure'] = 'Other sampled visual intersection'
            elif (folder/'shell.json').exists() and (bad:=shell_violation(load(folder/'shell.json'))):
                row.update(failure='Unsupported contact in visual geometry',violation=bad)
            elif exposures and not (root/(folder.name+'_exposures.json')).exists():
                row.update(pending=True,failure='Unverified candidate: missing exposure audit')
            elif exposures and (extra:=exposure_violation(root,folder,entry)):
                row.update(failure='Unsupported contact in exposure audit',violation=extra)
            else:
                if proximal:
                    row['proximal'] = proximal_violation(folder,entry)
                if proximal and row['proximal']['violations']:
                    row.update(failure='Loaded proximal visual gap',violation=row['proximal']['recomputed'])
                elif not receipt.exists():
                    row.update(pending=True,failure='Unverified candidate: missing receipt')
                else:
                    if load(receipt)!=verify(root,plan,record,i):
                        raise ValueError('Different confirmation receipt')
                    row.update(accepted=True,receipt=digest(receipt))
        rows.append(row)
    return dict(name=group,version=spec['version'],wrist=spec['wrist'],hand=spec['hand'],
                plan=digest(plan),physical_review=digest(record),rows=rows,
                counts={k:sum(r[k] for r in rows) for k in ('physical','accepted','pending')})


def exposure_violation(root,folder,entry):
    from experiments.common.exposure_shell import summarize
    report = load(root/(folder.name+'_exposures.json'))
    shell = report['shell']
    if (report['steps']!=entry['samples'] or report['world']!=entry['hash'] or
            report['initial']!=digest(folder/'initial.json') or shell['record']!=str(folder) or
            report['summary']!=summarize(shell,entry['samples'])):
        raise ValueError('Different exposure inputs or statistics')
    violation = shell_violation(shell)
    if report['passed']!=(violation is None):
        raise ValueError('Inconsistent exposure verdict')
    return violation


def compare(a,b):
    if (a['name']==b['name'] or [r['seed'] for r in a['rows']]!=[r['seed'] for r in b['rows']]
            or not a['rows'] or len(set(r['seed'] for r in a['rows']))!=len(a['rows'])):
        raise ValueError('Not a disjoint paired cohort')
    counts = dict(both=0,first_only=0,second_only=0,neither=0,pending=0)
    for x,y in zip(a['rows'],b['rows'],strict=True):
        if x['pending'] or y['pending']:
            counts['pending'] += 1
        elif x['accepted'] and y['accepted']:
            counts['both'] += 1
        elif x['accepted']:
            counts['first_only'] += 1
        elif y['accepted']:
            counts['second_only'] += 1
        else:
            counts['neither'] += 1
    return dict(scope='paired development only, not stability acceptance',first=a,second=b,paired=counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('groups',nargs=2)
    p.add_argument('dest',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--exposures',action='store_true')
    p.add_argument('--proximal',action='store_true')
    args = p.parse_args()
    result = compare(*(screen(args.root,g,exposures=args.exposures,proximal=args.proximal) for g in args.groups))
    if args.proximal:
        result['require_proximal'] = True
    if args.exposures:
        result['require_exposures'] = True
    if args.check:
        if result!=load(args.dest):
            raise ValueError('Screened comparison has changed')
    else:
        save(args.dest,result)
    print(result['paired'],flush=True)
