"""Verify action provenance, physical continuation audits and paired seed coverage."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.student.contact_report import digest, read
from experiments.student.split import representatives

ROOT=Path('out/student03/learn')


def collection(manifest):
    group=read(Path(__file__).with_name('split01.json'))['train']
    if group.keys()!=manifest['train'].keys():
        raise ValueError('Mismatched BC manifest')
    return list(representatives(group))[:8]


def queries(row):
    end=row['decisions']-1
    if end<1:
        raise ValueError('BC stopped before a handoff')
    return sorted({min(k,end) for k in (3,10,15,21,end)}-{0})


def labels(root,manifest):
    parent=digest(root/'bc.pt')
    items=[]
    for name in collection(manifest):
        trace=read(root/'bc_collect'/(name+'.json'))
        if (trace['parent']!=parent or trace['name']!=name or trace['stage']!='bc'
                or trace['part']!='collect' or trace['elapsed_ms']>4500):
            raise ValueError('Wrong BC trace')
        for i in queries(trace):
            key=f'{name}_{i}'
            r=read(root/'labels'/(key+'.json'))
            if (r['index']!=i or r['start']//100!=i or r['name']!=name or r['key']!=key
                    or r['parent']!=parent or r['record']!=trace['record'] or r['teacher']!=manifest['teacher_sha256']
                    or r['accepted']!=r['audit']['physical']
                    # A forbidden contact aborts before the last telemetry append.
                    or r['stop']-r['audit']['samples'] not in ((0,) if r['accepted'] else (0,1))):
                raise ValueError(f'Bad handoff: {key}')
            if r['accepted'] and (r['stop']!=manifest['train'][name]['samples'] or r['stop']-r['start']<300
                                  or r['path']!=f'fresh/{parent}/{key}.pt'):
                raise ValueError(f'Partial or mismatched label: {key}')
            if not r['accepted'] and 'path' in r:
                raise ValueError('Negative recovery cannot be used for training')
            items.append(r)
    if {r['key'] for r in items}!={p.stem for p in (root/'labels').glob('*.json')}:
        raise ValueError('Extra label')
    return items


def summarize(root=ROOT):
    path=root.parent/'manifest.json'
    manifest=read(path)
    parts=read(Path(__file__).with_name('split01.json'))
    for k in ('train','val'):
        if parts[k].keys()!=manifest[k].keys():
            raise ValueError('Partition mismatch')
    queries=labels(root,manifest)
    fresh=sum(r['accepted'] for r in queries)
    data=dict(queries=len(queries),fresh=fresh,archived=len(manifest['corrections']),
              rejected=dict(Counter(r['failure'].split(' at ')[0] for r in queries if not r['accepted'])))
    for stage in ('bc','dagger'):
        fit=read(root/(stage+'.json'))
        if (fit['sha256']!=digest(root/(stage+'.pt')) or fit['manifest']!=digest(path)
                or fit['train_count']!=sum(r['decisions'] for r in manifest['train'].values())
                or fit['validation']['n']!=sum(r['decisions'] for r in manifest['val'].values())
                or fit['parent']!=(digest(root/'bc.pt') if stage=='dagger' else None)
                or fit['fresh']!=(fresh if stage=='dagger' else 0)
                or fit['corrections']!=(fresh+data['archived'] if stage=='dagger' else 0)):
            raise ValueError('Bad checkpoint metadata')
        report={k:fit[k] for k in ('sha256','validation','swapped','parameters')}
        report['epochs']=len(fit['history'])
        for part in (('val','test') if stage=='bc' else ('test',)):
            rows=[]
            for name in representatives(parts[part]):
                r=read(root/(stage+'_'+part)/(name+'.json'))
                if (r['stage']!=stage or r['part']!=part or r['parent']!=fit['sha256'] or r['name']!=name
                        or r['seed']!=parts[part][name]['seed'] or r['physical']!=r['audit']['physical']):
                    raise ValueError('Wrong evaluation')
                rows.append(r)
            report[part]=dict(n=len(rows),picked=sum(r['picked'] for r in rows),
                              physical=sum(r['physical'] for r in rows),median_ms=median(r['elapsed_ms'] for r in rows),
                              max_lift_mm=max(r['max_lift_mm'] for r in rows),
                              failed={r['name']:r['failure'] for r in rows if not r['physical']})
        data[stage]=report
    return data


def diagnostic(root=ROOT):
    manifest=read(root.parent/'manifest.json')
    probes=[read(root/'diagnosis'/(n+'.json'))['rows'] for n in collection(manifest)]
    drift={}
    for i in (0,1,3,5,10,15,21):
        rows=[p[i] for p in probes]
        if any(r['tick']//100!=i for r in rows):
            raise ValueError('Misaligned comparison')
        drift[i]=dict(max_mrad=median(r['max_mrad'] for r in rows),
                      left_mrad=median(r['left_mrad'] for r in rows),
                      vision_cosine=median(r['vision_cosine'] for r in rows),
                      arm_errors={k:median(r['arm_errors'][k] for r in rows) for k in rows[0]['arm_errors']})
    return drift


def matched_summary(root=ROOT):
    manifest=read(root.parent/'manifest.json')
    parts=read(Path(__file__).with_name('split01.json'))
    fit=read(root/'matched.json')
    if fit['sha256']!=digest(root/'matched.pt') or fit['manifest']!=digest(root.parent/'manifest.json'):
        raise ValueError('Matched checkpoint mismatch')
    matched={}
    for part in ('train','val'):
        names=list(representatives(parts[part]))
        accepted=[]
        failed={}
        for n in names:
            r=read(root/'latency'/(n+'.json'))
            if (r['name']!=n or r['accepted']!=r['audit']['physical']
                    or r['source']!=manifest[part][n]['sha256']):
                raise ValueError('Replay provenance')
            if r['accepted']:
                if r['audit']['samples']!=manifest[part][n]['samples']:
                    raise ValueError('Partial replay')
                accepted.append(n)
            else:
                failed[n]=r['audit']['failure']
        if accepted!=fit['names'][part]:
            raise ValueError('Unexpected training or evaluation set')
        count=sum(manifest[part][n]['decisions'] for n in accepted)
        if count!=(fit['train_count'] if part=='train' else fit['validation']['n']):
            raise ValueError('Wrong decision count')
        matched[part]=dict(n=len(names),accepted=len(accepted),failed=failed,decisions=count)
    results=[]
    for name in representatives(parts['val']):
        row=read(root/'matched_val'/(name+'.json'))
        if (row['name']!=name or row['stage']!='matched' or row['part']!='val' or row['parent']!=fit['sha256']
                or row['physical']!=row['audit']['physical'] or row['seed']!=parts['val'][name]['seed']):
            raise ValueError('Mismatched control rollout')
        results.append(row)
    matched['live']=dict(n=len(results),physical=sum(r['physical'] for r in results),
                         picked=sum(r['picked'] for r in results),median_ms=median(r['elapsed_ms'] for r in results),
                         max_lift_mm=max(r['max_lift_mm'] for r in results),
                         failures={r['name']:r['failure'] for r in results if not r['physical']})
    matched['validation']=fit['validation']
    matched['swapped']=fit['swapped']
    return matched


if __name__=='__main__':
    print(json.dumps(dict(**summarize(),drift=diagnostic(),matched=matched_summary()),indent=2,allow_nan=False))
