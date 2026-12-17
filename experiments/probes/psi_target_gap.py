"""CPU check: does the last sent target carry information beyond delivered joint angles?

Local cache only (out/student04/data): delivered (delayed, noisy) joint angles at each
100 ms decision and the 10 ms grid of sent targets `desired`. Velocities, torques and
touch are NOT in the local cache, so this is a lower bound on what the sensors explain.
Train statistics and ridge alpha (grouped CV over train scenes) only; val is read once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.probes.psi_transfer import MANIFEST, SPLIT, verify

ALPHAS = 10.**np.arange(-6, 3)


def sdk_to_actuator(domain):
    """Delivered packets are in SDK2 order, sent targets in MuJoCo actuator order."""
    from coforobo.env.bare import BareStation
    from coforobo_h2.proprio import actuator_map
    model, _ = BareStation.from_record(domain).build(fixed=True)
    return actuator_map(model)


def scene(path, lag, order):
    with np.load(path) as a:
        q, desired = a['measured'][:, order].astype('f8'), a['desired'].astype('f8')
    if not 0 < lag < 100:
        raise ValueError('Bad observation timing')
    frames = np.arange(1, len(q))
    previous = frames*10+(lag+9)//10-1
    keep = previous+30 < len(desired)
    frames, previous = frames[keep], previous[keep]
    return dict(q=q[frames], q_old=q[frames-1], target=desired[previous],
                d100=desired[previous+10]-desired[previous], d300=desired[previous+30]-desired[previous])


def load():
    split, manifest = Path('experiments/student/split01.json'), Path('out/student03/manifest.json')
    verify(split, SPLIT)
    verify(manifest, MANIFEST)
    groups = json.loads(split.read_text())
    out, order = {}, None
    for key in ('train', 'val'):
        rows = []
        for path in sorted(p for p in Path('out/student04/data').glob('*.npz') if p.stem in groups[key]):
            meta = Path('out/contact_rl/bare_dataset_single_100_meta/episodes')/path.stem/'result.json'
            domain = json.loads(meta.read_text())['domain']
            if order is None:
                order = sdk_to_actuator(domain)
            rows.append(scene(path, domain['rgb_lag_ms'], order))
        out[key] = rows
    if (len(out['train']), len(out['val'])) != (43, 9):
        raise ValueError('Unexpected split')
    return out


def stack(rows, name):
    return np.concatenate([r[name] for r in rows]), np.concatenate([np.full(len(r[name]), i) for i, r in enumerate(rows)])


def ridge(x, y, alpha):
    mu, sd = x.mean(0), x.std(0)+1e-9
    ym = y.mean(0)
    z = (x-mu)/sd
    w = np.linalg.solve(z.T@z+alpha*len(z)*np.eye(z.shape[1]), z.T@(y-ym))
    return lambda u: ((u-mu)/sd)@w+ym


def fit(train, val, inputs, output):
    x = np.concatenate([stack(train, k)[0] for k in inputs], 1)
    y, g = stack(train, output)
    folds = g % 5
    def cv(alpha):
        return np.mean([np.abs(ridge(x[folds != f], y[folds != f], alpha)(x[folds == f])-y[folds == f]).mean()
                        for f in range(5)])
    alpha = min(ALPHAS, key=cv)
    f = ridge(x, y, alpha)
    xv = np.concatenate([stack(val, k)[0] for k in inputs], 1)
    yv = stack(val, output)[0]
    return np.abs(f(xv)-yv)*1000, alpha


def main():
    data = load()
    train, val = data['train'], data['val']
    q, _ = stack(val, 'q')
    target, _ = stack(val, 'target')
    active = stack(train, 'd300')[0].std(0) > 1e-4  # joints that actually move in train
    mrad = lambda e: dict(all=round(float(e.mean()), 3), active=round(float(e[:, active].mean()), 3))
    report = dict(
        active_joints=int(active.sum()),
        decisions=dict(train=len(stack(train, 'q')[0]), val=len(q)),
        gap_target_minus_q_mrad=mrad(np.abs(target-q)*1000),
        d100_mrad=mrad(np.abs(stack(val, 'd100')[0])*1000),
        d300_mrad=mrad(np.abs(stack(val, 'd300')[0])*1000),
        ridge={},
    )
    cases = {
        'gap<-q': (['q'], 'gap'),
        'gap<-q,q_old': (['q', 'q_old'], 'gap'),
        'd100<-q': (['q'], 'd100'),
        'd100<-q,q_old': (['q', 'q_old'], 'd100'),
        'd100<-q,target': (['q', 'target'], 'd100'),
        'd100<-q,q_old,target': (['q', 'q_old', 'target'], 'd100'),
        'd300<-q': (['q'], 'd300'),
        'd300<-q,q_old': (['q', 'q_old'], 'd300'),
        'd300<-q,target': (['q', 'target'], 'd300'),
        'd300<-q,q_old,target': (['q', 'q_old', 'target'], 'd300'),
    }
    for rows in (train, val):
        for r in rows:
            r['gap'] = r['target']-r['q']
    for name, (inputs, output) in cases.items():
        err, alpha = fit(train, val, inputs, output)
        report['ridge'][name] = dict(val_mae_mrad=mrad(err), alpha=float(alpha))
    print(json.dumps(report, indent=1))
    Path('out/psi11_transfer/target_gap.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
