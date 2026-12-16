"""Receipt integrity and paired ablation report. Pickup and dosing are not full-cycle tests."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.student.split import representatives

ROOT=Path('out/student04')


def load(name):
    return json.loads(Path(__file__).with_name(name+'.json').read_text())


def check_model(name,sha):
    if hashlib.sha256((ROOT/(name+'.npz')).read_bytes()).hexdigest()!=sha:
        raise ValueError(f'Unfrozen checkpoint {name}')


def series(part):
    if part in ('freshA','freshB'):
        return {f'fresh_{seed}':seed for seed in load('grasp04')[part]}
    if part=='dose_new':
        return {f'fresh_{seed}':seed for seed in load('dose04')['fresh']}
    group=load('split01')['val' if part in ('dose','val') else 'test']
    return {n:group[n]['seed'] for n in representatives(group)}


def results(model,part,sha,blind=False):
    check_model(model,sha)
    rows=[]
    for name,seed in series(part).items():
        key=name+('_blind' if blind else '')
        r=json.loads((ROOT/model/part/(key+'.json')).read_text())
        if r['sha256']!=sha or r['blind']!=blind or r['name']!=name or r['seed']!=seed:
            raise ValueError(f'Mismatched trial: {key}')
        if name.startswith('fresh_') and r.get('coffee')!='hybrid-2':
            raise ValueError('Wrong material model on fresh scenes')
        if r['passed']:
            if r['failure'] or not r['continuous'] or not r['picked']:
                raise ValueError('Invalid grip')
            if part!='val' and not blind and not r['replay']:
                raise ValueError('Missing physical replay')
            if part.startswith('dose'):
                if (r['samples']!=20000 or not r['pickup'] or not r['valid_dose'] or r['dose']!=1
                        or r['pressed_ms']<80 or r['peak_pad']>6 or r['lost']>.02 or r['coffee_fault']):
                    raise ValueError('Invalid dose')
                if part!='dose' and r['basket_g']<17.64:
                    raise ValueError('Short fill')
            elif (r['samples']!=6250 or r['end_min_mm']<=110 or r['end_tilt_deg']>3 or r['level_ms']<250
                  or r['end_min_grip_N']<=.5):
                raise ValueError('Invalid hold')
        rows.append(r)
    if len({r['seed'] for r in rows})!=len(rows):
        raise ValueError('Repeated scene')
    return rows


def select():
    plan=load('dose04')
    return max(plan['models'],key=lambda m:sum(r['passed'] for r in results(m,'dose',plan['models'][m])))


def stats(rows):
    passed=[r for r in rows if r['passed']]
    result=dict(n=len(rows),passed=len(passed),replays=sum(r.get('replay',False) for r in passed),
                paths=len({tuple(r['visits']) for r in rows}),
                failures=dict(Counter(r['failure'] or r.get('coffee_fault') or 'Partial' for r in rows if not r['passed'])))
    if 'dose' in rows[0]:
        result.update(pickup=sum(r['pickup'] for r in rows),seated=sum(r['seated_ms']>=100 for r in rows),
                      full_switch=sum(r['dose']==1 for r in rows),
                      minimum_basket_g=min((r['basket_g']for r in passed if 'basket_g'in r),default=None))
    elif passed:
        result.update(low_mm=min(r['end_min_mm']for r in passed),tilt_max=max(r['end_tilt_deg']for r in passed),
                      tilt_median=median(r['end_tilt_deg']for r in passed),min_grip_N=min(r['end_min_grip_N']for r in passed))
    return result


def summary():
    grasp=load('grasp04')
    heldout=grasp['freshA']+grasp['freshB']+load('dose04')['fresh']
    if len(heldout)!=60 or len(set(heldout))!=60 or min(heldout)<1300000000:
        raise ValueError('Fresh groups must be disjoint')
    pickup={part:{kind:stats(results(grasp['name'],part,grasp['sha256'],kind=='blind'))
                  for kind in ('vision','blind')} for part in ('val','test','freshA','freshB')}
    candidates=load('dose04')['models']
    choice=select()
    dose={part:stats(results(choice,part,candidates[choice])) for part in ('dose_test','dose_new')}
    return dict(pickup=pickup,validation={m:stats(results(m,'dose',sha)) for m,sha in candidates.items()},
                selected=choice,**dose)


if __name__=='__main__':
    print(json.dumps(summary(),indent=2,allow_nan=False))
