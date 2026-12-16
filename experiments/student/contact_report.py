"""Read-only paired validation, fixed validation-only seed choice, holdout and recovery."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median

from experiments.student.split import representatives

ROOT = Path('out/expert/fit03')
PRIOR = Path('out/expert/fit01/checkpoint_0024.pt')
SEEDS = ('31','47','83')
CKPT = 'checkpoint_0040.pt'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root,part,mode,group):
    prefix = part=='recovery'
    cases = [(n,i) for n in representatives(group) for i in (15,21)] if prefix else [(n,0) for n in group]
    sha = digest(root/mode/CKPT) if mode in SEEDS else None
    prior = digest(PRIOR) if mode!='plain' else None
    rows=[]
    for name,i in cases:
        key = name+(f'_{i}' if i else '')
        r = read(root/part/mode/(key+'.json'))
        if (r['name']!=key or r['episode']!=name or r['mode']!=mode or r['index']!=i or r['prior']!=prior
                or r['sha256']!=sha or r['success']!=r['audit']['physical']
                or (r['success'] and (r['stop']!=group[name]['samples'] or r['floor']<=.5))):
            raise ValueError(f'Bad audit for {part}/{mode}/{key}')
        if prefix:
            old = read(root.parent/'fit02'/'old'/(key+'.json'))
            if not r['start']['verified'] or r['start']!=old['start'] or r['prefix']!=old['prefix']:
                raise ValueError('Mismatched BC state')
        elif r['start'] is not None:
            raise ValueError('Unexpected student prefix')
        rows.append(r)
    loads = [r['floor'] for r in rows if r['success']]
    return dict(passed=len(loads),n=len(rows),min_N=min(loads,default=0.),median_N=median(loads) if loads else 0.,
                failed={r['name']:r['failure'] for r in rows if not r['success']},
                mean_force_action=sum(r['force_u'] or 0. for r in rows)/len(rows))


def select(root,val):
    # The independent test and the student handoffs do not enter this choice.
    def score(seed):
        result=audit(root,'val',seed,val)
        return result['passed'],result['min_N']
    return max(SEEDS,key=score)


def training(root,group,seed):
    import torch
    folder=root/seed
    meta=torch.load(folder/CKPT,weights_only=True,map_location='cpu')['meta']
    cfg=read(folder/'config.json')['ppo']
    if (meta['controller']!='contact-v3' or meta['prior_sha256']!=digest(PRIOR) or cfg['seed']!=int(seed)
            or {Path(n).stem for n in meta['refs']}!=group.keys() or meta['iteration']!=40):
        raise ValueError('Wrong checkpoint')
    plan=read(folder/'windows.json')
    entries=[json.loads(line) for line in (folder/'train.log').read_text().splitlines() if line.startswith('{')]
    actual=[r for r in entries if 'window' in r]
    updates=[r for r in entries if 'iter' in r]
    if len(plan)!=40 or [r['iter'] for r in updates]!=list(range(1,41)) or updates[-1]!=meta['stats']:
        raise ValueError('Missing training updates')
    states=set()
    requests=set()
    seen=set()
    pushes=0
    for step,(windows,r) in enumerate(zip(plan,actual,strict=True),start=1):
        if r['window']!=step or len(windows)!=10:
            raise ValueError('Missing workers')
        for p,s in zip(windows,r['starts'],strict=True):
            name=s['name']
            if Path(p['ref_path']).stem!=name or s['seed']!=group[name]['seed'] or s['phase']!=p['phase']:
                raise ValueError('Worker mismatch')
            if s['phase']=='student' and s['verified'] and Path(p['prefix']).stem==name:
                requests.add((name,p['index']))
                states.add((name,s['tick']))
            elif s['phase']=='loaded' and s['loaded'] and Path(p['path']).stem==name:
                if read(root/'starts'/(name+'.json'))['tick']!=s['tick']:
                    raise ValueError('Wrong loaded start')
                seen.add(name)
            else:
                raise ValueError('Wrong window')
            pushes+=len(p.get('pushes',[]))
    if seen!=group.keys() or len(requests)!=24 or pushes!=160:
        raise ValueError('Unexpected coverage')
    return dict(refs=len(seen),requests=len(requests),states=len(states),pushes=pushes,
                updates=len(updates),sha256=digest(folder/CKPT),
                boost=meta['boost'],physics_steps=meta['stats']['physics_steps'])


def summary(root=ROOT):
    parts=read(Path(__file__).with_name('split01.json'))
    seed=select(root,parts['val'])
    data=dict(selected=seed,training={s:training(root,parts['train'],s) for s in SEEDS})
    for part,modes in [('val',('legacy','plain','anchor',*SEEDS)),('recovery',('legacy','plain','anchor',seed)),
                       ('test',('legacy','plain','anchor','constant',seed))]:
        group=parts['test' if part=='test' else 'val']
        data[part]={mode:audit(root,part,mode,group) for mode in modes}
    if abs(data['val'][seed]['mean_force_action']-data['test']['constant']['mean_force_action'])>1.e-10:
        raise ValueError('Constant action does not match the validation mean')
    baseline=audit_pairs(root,parts['test'],seed)
    data['constant_comparison']=baseline
    return data


def audit_pairs(root,group,seed):
    def floor(mode,name):
        return read(root/'test'/mode/(name+'.json'))['floor']
    differences={n:floor(seed,n)-floor('constant',n) for n in group}
    return dict(median_difference_N=median(differences.values()),
                larger=sum(d>0 for d in differences.values()),smaller=sum(d<0 for d in differences.values()),
                per_episode_N=differences)


if __name__=='__main__':
    print(json.dumps(summary(),indent=2,allow_nan=False))
