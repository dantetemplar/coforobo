"""Check every BC and DAgger receipt before publishing a student-only manifest."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.student.contact_report import CKPT, ROOT, digest, read, select


def summarize(out=Path('out/student03')):
    parts=read(Path(__file__).with_name('split01.json'))
    teacher=select(ROOT,parts['val'])
    sha=digest(ROOT/teacher/CKPT)
    groups={}
    rejects={}
    verified=set()

    def artifact(key,folder,expected_samples):
        data=read(out/folder/(key+'.json'))
        check=read(out/'verified'/(key+'.json'))
        if (data['sha256']!=sha or data['key']!=key or check['key']!=key
                or data['data_sha256']!=check['data_sha256'] or check['samples']!=expected_samples
                or check['correction']!=(folder=='corrections')):
            raise ValueError(f'Unverified artifact {folder}/{key}')
        verified.add(key)
        return dict(path=f'{folder}/{key}.pt',samples=expected_samples,sha256=check['data_sha256'])

    for part in ('train','val'):
        group={}
        for name,meta in parts[part].items():
            info=read(out/'staging'/(name+'.json'))
            if (info['name']!=name or info['index']!=0 or info['sha256']!=sha
                    or info['accepted']!=info['audit']['physical']):
                raise ValueError(name)
            if not info['accepted']:
                rejects[name]=info['failure']
                continue
            if info['stop']!=meta['samples'] or info['start']!=0:
                raise ValueError('Truncated demonstration')
            row=artifact(name,'cache',meta['samples'])
            frames=read(out/'cache'/(name+'.json'))['frames']
            if frames not in (meta['frames'],meta['frames']-1):
                raise ValueError('Bad frame count')
            group[name]=dict(**row,decisions=frames)
        groups[part]=group
    paths=sorted(Path('out/student01/collect').glob('*.json'))
    if len(paths)!=8:
        raise ValueError('Missing on-policy source records')
    corrections={}
    failures={}
    for path in paths:
        end=read(path)['decisions']-1
        for i in sorted({5,15,min(21,end),end}):
            key=path.stem+f'_{i}'
            info=read(out/'corrections'/(key+'.json'))
            if (path.stem not in parts['train'] or info['name']!=path.stem or info['index']!=i
                    or info['start']//100!=i or info['accepted']!=info['audit']['physical'] or info['sha256']!=sha):
                raise ValueError(f'Bad handoff {key}')
            if info['accepted']:
                if info['stop']!=parts['train'][path.stem]['samples'] or info['stop']-info['start']<300:
                    raise ValueError('Invalid correction horizon')
                corrections[key]=artifact(key,'corrections',300)
            else:
                failures[key]=info['failure']
    if {p.stem for p in (out/'verified').glob('*.json')}!=verified:
        raise ValueError('Unexpected student artifacts')
    pilot={}
    for kind in ('exact','sparse','delayed'):
        rows=[read(p) for p in sorted((out/kind).glob('*.json'))]
        n,part=(9,'val') if kind=='delayed' else (2,'train')
        if len(rows)!=n or any(r['name'] not in groups[part] for r in rows):
            raise ValueError('Incorrect replay pilot')
        if kind=='exact' and not all(r['exact'] and r['audit']['physical'] for r in rows):
            raise ValueError('Failed 1 kHz action transfer')
        pilot[kind]=dict(n=len(rows),passed=sum(r['audit']['physical'] for r in rows))
    manifest=dict(schema='aligned-contact-03',teacher_sha256=sha,**groups,corrections=corrections)
    stats={part:dict(episodes=len(group),decisions=sum(r['decisions'] for r in group.values()),
                     samples=sum(r['samples'] for r in group.values())) for part,group in groups.items()}
    return manifest,dict(**stats,verified=len(verified),rejected=rejects,corrections=len(corrections),
                         failed_handoffs=failures,pilot=pilot)


if __name__=='__main__':
    manifest,stats=summarize()
    Path('out/student03/manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps(stats,indent=2,allow_nan=False))
