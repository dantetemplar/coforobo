"""Initialize a fast pressure/IMU policy by reward search in native H2 contact branches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.dex3 import Dex3Skin
from experiments.common.policy import OUT
from experiments.common.proprio import SensorBus
from experiments.feedback.reflex import AXES, LIMIT, PERIOD, SIZE, Reflex
from experiments.common.replay_sensors import scene

ROOT = OUT/'reflex_01'
SOURCES = tuple(OUT/f'transformer_01/demos/{i:02d}_clean/world.npz' for i in range(4))


class Branch:
    def __init__(self):
        self.m = scene()
        self.d = mj.MjData(self.m)
        self.skin = Dex3Skin(self.m)
        self.bus = SensorBus(self.m)
        self.tool = self.m.body('basket').id
        self.torso = self.m.body('torso_link').id
        self.fingers = [self.m.body('left_hand_'+f+'_link').id for f in ('thumb_2', 'middle_1', 'index_1')]
        self.station = self.m.body('grinder').pos.copy()
        self.data = []
        for path in SOURCES:
            with np.load(path) as a:
                self.data.append((a['qpos'][6400:7200], a['qvel'][6400:7200], a['ctrl'][6400:7200], a['grinder_xy']))

    def score(self, params, mode, seed, index):
        random = np.random.default_rng([seed, index])
        x, v, commands, offset = self.data[index]
        m, d = self.m, self.d
        m.body('grinder').pos[:2] = self.station[:2]+offset
        mj.mj_resetData(m, d)
        start = int(random.integers(30, 180))
        d.qpos[:] = x[start]
        d.qvel[:] = v[start]
        d.ctrl[:] = commands[start]
        mj.mj_forward(m, d)
        self.bus.reset()
        self.bus.latch(d.sensordata, self.skin.sample(d))
        reflex = Reflex(params)
        reflex.pressure = self.skin.sample(d)[0, :21].reshape(3, 7).sum(1)
        amplitude = random.uniform(30, 65) if mode == 'body' else random.uniform(7., 13.)
        direction = random.uniform(-np.pi, np.pi) if mode == 'body' else random.uniform(-1., -.05)
        if index % 2 and mode == 'hand':
            direction += np.pi
        force = amplitude*np.array([np.cos(direction), np.sin(direction)])
        length, span = (400, 100) if mode == 'body' else (140, 55)
        applied = d.xfrc_applied[self.torso if mode == 'body' else self.tool, :2]
        base = d.xmat[self.torso].reshape(3, 3)[:, 2].copy()
        score = 0.
        peak = 0.
        load = np.zeros(3)
        wrench = np.zeros(6)
        for i in range(length):
            if i == 30:
                applied[:] = force
            elif i == 30+span:
                applied[:] = 0.
            mj.mj_step1(m, d)
            if i % PERIOD == 0:
                packet = self.bus.read(d.sensordata)
                delta = reflex.update(packet.touch[0], packet.imu)
            control = commands[start+i].copy()
            if mode == 'body':
                # Preserve the nominal ankle stabilizer using the pelvis IMU.
                control[[5, 11]] = .90*packet.imu[0, 2]+.06*packet.imu[0, 5]
            control[AXES] += delta
            d.ctrl[:] = np.clip(control, *m.actuator_ctrlrange.T)
            mj.mj_step2(m, d)
            if i % PERIOD == PERIOD-1:
                self.bus.latch(d.sensordata, self.skin.sample(d))
            if mode == 'body':
                axis = d.xmat[self.torso].reshape(3, 3)[:, 2]
                score -= 5000.*np.square(axis-base).sum()+.01*np.square(delta/LIMIT).sum()
            else:
                load[:] = 0.
                geoms = d.contact.geom
                hits = np.flatnonzero((geoms == m.geom('handle').id).any(1))
                for j in hits:
                    other = sum(geoms[j])-m.geom('handle').id
                    body = m.geom_bodyid[other]
                    if body in self.fingers:
                        mj.mj_contactForce(m, d, j, wrench)
                        load[self.fingers.index(body)] += wrench[0]
                peak = max(peak, load.sum())
                score += 1.-.00008*load.sum()**2-.01*np.square(delta/LIMIT).sum()
                if load.min() <= .5:
                    score -= length
                    break
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError('Bad branch')
        return score/length-.004*peak


ENV = None


def evaluate(job):
    global ENV
    if ENV is None:
        ENV = Branch()
    return ENV.score(*job)


def save(path, params):
    with path.open('xb') as f:
        np.savez(f, weights=params, period=PERIOD)


def train(folder, workers):
    folder.mkdir(parents=True, exist_ok=False)
    random = np.random.default_rng(814035)
    means = np.zeros(SIZE)
    history = []
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for mode, axes in [('hand', slice(6, SIZE)), ('body', slice(0, 6))]:
            std = np.full(SIZE, .28)
            for k in range(7):
                pop = np.tile(means, (12, 1))
                pop[1:, axes] += random.normal(size=pop[1:, axes].shape)*std[axes]
                pop = pop.clip(-1.2, 1.2)
                jobs = [(p, mode, 845818+k, i) for p in pop for i in range(len(SOURCES))]
                scores = np.asarray(list(pool.map(evaluate, jobs))).reshape(len(pop), -1).mean(1)
                best = pop[np.argsort(-scores)[:4], axes]
                means[axes] = best.mean(0)
                std[axes] = np.maximum(.7*best.std(0)+.3*std[axes], .04)
                history.append(dict(mode=mode, generation=k, scores=scores.tolist(), params=means.tolist()))
                print(mode, k, round(float(scores[0]), 4), round(float(scores.max()), 4), flush=True)
            save(folder/(mode+'.npz'), means)
    with (folder/'search.json').open('x') as out:
        json.dump(history, out, indent=2, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=ROOT/'init')
    p.add_argument('--workers', type=int, default=5)
    args = p.parse_args()
    train(args.folder, args.workers)
