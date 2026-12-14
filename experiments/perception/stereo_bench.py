"""Stage 0 benchmark: depth from the rectified H2 stereo pair vs renderer truth.

collect: rectified pairs (matching grid), renderer z and per-pixel classes at
         recorded states of development episodes (training seeds only).
sgbm:    classical matcher, CPU.
score:   per-method metrics in the work zone (0.15..1.2 m), per class.
Truth is used only here, for evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.perception import stereo_rgbd as s
from experiments.common.bare import BareStation
from experiments.common.cell_teacher import save

CLASSES = ('other', 'mat', 'portafilter', 'hand', 'robot', 'grinder', 'espresso', 'tamper', 'counter', 'unlabelled')
TICKS = (0, 3000, 5000, 9000, 12000, 15000, 20000, 26000, 30000, 34000)
SOURCES = ('turn0', 'turn1', 'turn2', 'turn3')
CRITERION = dict(median_mm=5., valid=.90)


def classes(m):
    out = np.zeros(m.ngeom, np.int8)
    for g in range(m.ngeom):
        body = m.geom_bodyid[g]
        root = m.body(m.body_rootid[body]).name
        name = m.geom(g).name
        if root == 'basket':
            out[g] = 2
        elif root == 'pelvis':
            out[g] = 3 if 'hand' in m.body(body).name else 4
        elif root in ('grinder', 'espresso', 'tamper'):
            out[g] = {'grinder': 5, 'espresso': 6, 'tamper': 7}[root]
        elif name == 'mat':
            out[g] = 1
        elif name in ('counter', 'cabinet'):
            out[g] = 8
    return out


def collect(root, dest):
    dest.mkdir(exist_ok=False, parents=True)
    g = s.Geometry()
    rows = dict(left=[], right=[], z=[], cls=[])
    meta = []
    for name in SOURCES:
        folder = root/name
        info = json.loads((folder/'initial.json').read_text())
        cfg = BareStation.draw(info['domain']['seed'])
        if cfg.seed >= 10**9:
            raise ValueError('Reserved scene')
        m, bed = cfg.build()
        table = classes(m)
        with np.load(folder/'world.npz') as w:
            q, dose = w['qpos'], w['dose']
        eyes = s.Eyes(m, g)
        try:
            for t in TICKS:
                if t >= len(q):
                    continue
                # Settled initial bed; the visible mound is approximate here.
                left, right = eyes.pair(q[t], bed.surface(), float(dose[t]), t, cfg.noise,
                                        np.random.default_rng([cfg.seed, 7777, t]))
                z, ids = eyes.truth(q[t], bed.surface(), float(dose[t]), t)
                c = np.where(ids >= 0, table[ids.clip(0)], 9).astype(np.int8)
                for k, v in zip(('left', 'right', 'z', 'cls'), (left, right, z, c)):
                    rows[k].append(v)
                meta.append(dict(source=name, seed=cfg.seed, tick=t, world=digest(folder/'world.npz')))
                print(name, t, flush=True)
        finally:
            eyes.close()
    with (dest/'frames.npz').open('xb') as f:
        np.savez_compressed(f, **{k: np.stack(v) for k, v in rows.items()})
    save(dest/'frames.json', dict(geometry=g.describe(), frames=meta, classes=CLASSES,
                                  scope='stage 0 depth benchmark; renderer truth for evaluation only',
                                  data=digest(dest/'frames.npz')))


def run_sgbm(folder):
    with np.load(folder/'frames.npz') as d:
        left, right = d['left'], d['right']
    disp = np.stack([s.sgbm(a, b) for a, b in zip(left, right)])
    with (folder/'sgbm.npz').open('xb') as f:
        np.savez_compressed(f, disparity=disp.astype('f'))


def score(folder, method):
    with np.load(folder/'frames.npz') as d:
        z, cls = d['z'], d['cls']
    with np.load(folder/f'{method}.npz') as d:
        disp = d['disparity'].astype('f')
    if disp.shape != z.shape:
        raise ValueError('Different output grid')
    est = s.depth(disp)
    zone = np.isfinite(z) & (z > .15) & (z < 1.2)
    # Exclude pixels whose true partner leaves the right matching image.
    xs = np.arange(z.shape[2])[None, None, :]+s.MAX_DISPARITY-s.FOCAL*s.BASELINE/np.where(zone, z, 1.)
    zone &= xs >= 0
    ok = np.isfinite(est) & zone
    err = abs(est-z)*1000

    def summary(mask):
        n = int(mask.sum())
        good = ok & mask
        e = err[good]
        return dict(pixels=n, valid=float(good.sum()/max(n, 1)),
                    median_mm=float(np.median(e)) if len(e) else None,
                    p90_mm=float(np.percentile(e, 90)) if len(e) else None,
                    within5mm=float((e <= 5).sum()/max(n, 1)), within10mm=float((e <= 10).sum()/max(n, 1)))
    result = dict(method=method, all=summary(zone),
                  per_class={c: summary(zone & (cls == i)) for i, c in enumerate(CLASSES) if (zone & (cls == i)).any()},
                  per_frame=[summary(zone[k:k+1] & np.ones_like(zone[k:k+1])) for k in range(len(z))])
    result['passes'] = bool(result['all']['valid'] >= CRITERION['valid'] and
                            result['all']['median_mm'] is not None and result['all']['median_mm'] <= CRITERION['median_mm'])
    save(folder/f'{method}_score.json', result)
    a = result['all']
    print(method, 'valid', round(a['valid'], 3), 'median', a['median_mm'], 'p90', a['p90_mm'], 'pass', result['passes'])
    for c, v in result['per_class'].items():
        print(f'  {c:12s} valid {v["valid"]:.3f} median {v["median_mm"]} p90 {v["p90_mm"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    a = sub.add_parser('collect')
    a.add_argument('root', type=Path)
    a.add_argument('dest', type=Path)
    b = sub.add_parser('sgbm')
    b.add_argument('folder', type=Path)
    c = sub.add_parser('score')
    c.add_argument('folder', type=Path)
    c.add_argument('method')
    args = p.parse_args()
    if args.task == 'collect':
        collect(args.root, args.dest)
    elif args.task == 'sgbm':
        run_sgbm(args.folder)
    else:
        score(args.folder, args.method)
