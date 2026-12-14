"""Reward search on short native H2 airborne branches, with grouped held-out tests."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.feedback.air_feedback import Feedback, AXES, FEATURES
from experiments.common.cell_teacher import save
from experiments.paired.paired_scene import station
from experiments.common.dex3 import Dex3Skin
from experiments.common.proprio import SensorBus

TRAIN = (0, 5, 10, 15)
TEST = (1, 4, 9, 14)
N = 220


class Branch:
    def __init__(self, path, route):
        self.route = route
        folder = path/f'{route//2:02d}'
        meta = json.loads((folder/'results.json').read_text())
        self.cfg = station(meta['seed'], route, jitter=meta.get('jitter', 1.))
        self.m, _ = self.cfg.build()
        m = self.m
        self.tool = m.body('basket').id
        self.palm = m.body('left_hand_mount').id
        self.digits = {m.body(f'left_hand_{key}_link').id: j for j, key in enumerate(('thumb_2', 'middle_1', 'index_1'))}
        self.sleeve = {i for i in range(m.ngeom) if m.geom(i).name.startswith('sleeve_')}
        self.skin, self.bus = Dex3Skin(m), SensorBus(m)
        self.feet = {m.body(f'{side}_ankle_pitch_link').id for side in ('left','right')}
        self.ground = set(np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_PLANE))
        with np.load(folder/f'{route%2}_live.npz') as data:
            self.q, self.v, self.u = [data[k] for k in ('qpos','qvel','ctrl')]
        if len(self.q) < 6750:
            raise ValueError('Need a complete airborne reference')

    def run(self, args):
        weights, start, span, fx, fy, *mode = args
        m, d = self.m, mj.MjData(self.m)
        d.qpos[:] = self.q[start]
        d.qvel[:] = self.v[start]
        if d.qpos[55] < 1.175:
            raise ValueError('Not elevated before test')
        d.ctrl[:] = self.u[start]
        mj.mj_forward(m, d)
        skin, bus = self.skin, self.bus
        bus.latch(d.sensordata, skin.sample(d))
        feedback = Feedback(weights, mode=mode[0] if mode else 'fusion')
        worst, peak, minimum, tilt, effort = 0., 0., 200., 0., 0.
        finger, wrench = np.zeros(3), np.empty(6)
        for i in range(N):
            d.xfrc_applied[self.tool, :2] = (fx, fy) if 40 <= i < 40+span else 0.
            mj.mj_step1(m, d)
            cmd = feedback.apply(self.u[start+i], bus.last_touch[0], bus.last_tau[31:38])
            d.ctrl[:] = np.clip(cmd, *m.actuator_ctrlrange.T)
            mj.mj_step2(m, d)
            bus.latch(d.sensordata, skin.sample(d))
            finger.fill(0.)
            unexpected = False
            for j, c in enumerate(d.contact):
                a, b = c.geom
                if a in self.ground or b in self.ground:
                    if m.geom_bodyid[b if a in self.ground else a] not in self.feet:
                        unexpected = True
                    continue
                if a in self.sleeve or b in self.sleeve:
                    digit = self.digits.get(m.geom_bodyid[b if a in self.sleeve else a])
                    if digit is None:
                        unexpected = True
                    else:
                        mj.mj_contactForce(m, d, j, wrench)
                        finger[digit] += wrench[0]
                elif {m.geom(a).name, m.geom(b).name} != {'tamper_base', 'mat'}:
                    unexpected = True
            offset = d.xmat[self.palm].reshape(3, 3).T@(d.xpos[self.tool]-d.xpos[self.palm])
            if i == 0:
                origin = offset
            worst = max(worst, 1000*np.linalg.norm(offset-origin))
            peak = max(peak, finger.sum())
            minimum = min(minimum, finger.min())
            tilt = max(tilt, np.degrees(np.arccos(np.clip(d.xmat[self.tool, 8], -1, 1))))
            effort += finger.sum()
            if unexpected or minimum <= .5 or tilt > 3 or d.warning.number.any():
                break
        success = bool(i == N-1 and not unexpected and minimum > .5 and tilt <= 3 and not d.warning.number.any())
        if i < 40:
            raise ValueError('Unsupported or invalid before pulse')
        score = 2.*success+i/N-.12*worst-.06*tilt-.001*peak-.002*effort/(i+1)
        return dict(success=success, integrated=i+1, reward=float(score), displacement_mm=float(worst),
                    tilt_deg=float(tilt), peak_N=float(peak), min_finger_N=float(minimum), mean_N=float(effort/(i+1)))


BRANCHES = {}


def evaluate(job):
    route, args = job
    return BRANCHES[route].run(args)


def scenarios(routes, seed, n):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        direction = rng.uniform(-np.pi, np.pi)
        mag = rng.uniform(5., 16.) if i % 9 else 0.
        cases.append((routes[i % len(routes)], int(rng.integers(6320, 6490)), int(rng.integers(35, 75)),
                      mag*np.cos(direction), mag*np.sin(direction)))
    return cases


def run(root, dest, mode, workers):
    rng = np.random.default_rng(70623)
    routes = TEST if mode in ('test', 'ablate') else TRAIN
    for k in routes:
        BRANCHES[k] = Branch(root/'test', k)
    zero = np.zeros((len(AXES), FEATURES))
    with get_context('fork').Pool(workers) as pool:
        def batch(candidates, cases):
            return pool.map(evaluate, [(r, (x, *p)) for x in candidates for r, *p in cases], chunksize=1)
        if mode == 'ablate':
            cases = scenarios(TEST, 59135, 48)
            weights = np.load(dest/'reflex.npz')['weights']
            original = json.loads((dest/'test.json').read_text())
            rows = {}
            for name in ('fusion', 'touch', 'torque'):
                group = pool.map(evaluate, [(r, (weights, *p, name)) for r, *p in cases], chunksize=1)
                rows[name] = [dict(route=r, start=t+40, span=s, fx=fx, fy=fy, **result)
                              for (r, t, s, fx, fy), result in zip(cases, group, strict=True)]
                if name == 'fusion' and rows[name] != original[1]:
                    raise ValueError('Non-reproducible branch comparison')
                print(name, sum(r['success'] for r in group), len(group), flush=True)
            save(dest/'ablation.json', rows)
        elif mode == 'train':
            dest.mkdir(exist_ok=False, parents=True)
            mean, std = zero.copy(), np.full_like(zero, .26)
            rows = []
            for k in range(10):
                cases = scenarios(routes, 47190+k, 8)
                population = [zero, mean, *rng.normal(mean, std, (12, *mean.shape))]
                trials = batch(population, cases)
                scores = np.array([t['reward'] for t in trials]).reshape(len(population), -1).mean(1)
                elite = np.array(population)[scores.argsort()[-4:]]
                mean = .2*mean+.8*elite.mean(0)
                std = np.maximum(.045, .4*std+.6*elite.std(0))
                rows.append(dict(cases=cases, rewards=scores.tolist(), mean=mean.tolist(), trials=trials))
                print(k, scores[0], scores[1], scores.max(), flush=True)
            with (dest/'reflex.npz').open('xb') as f:
                np.savez(f, weights=mean)
            save(dest/'train.json', rows)
        else:
            cases = scenarios(routes, 59135 if mode == 'test' else 32016, 48)
            candidates = [zero] if mode == 'probe' else [zero, np.load(dest/'reflex.npz')['weights']]
            trials = batch(candidates, cases)
            rows = []
            for j in range(len(candidates)):
                group = trials[j*len(cases):(j+1)*len(cases)]
                results = [dict(route=r, start=t+40, span=s, fx=fx, fy=fy, **result)
                           for (r, t, s, fx, fy), result in zip(cases, group, strict=True)]
                rows.append(results)
                print(mode, j, sum(r['success'] for r in results), len(results), flush=True)
            save(dest/(mode+'.json'), rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('mode', choices=['probe','train','test','ablate'])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    run(**vars(args))
