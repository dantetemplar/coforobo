"""Reward-driven policy search on the native Wbc-H2-Pickup scene (CPU)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from coforobo.world.wrist_observer import NIGHT, TRAIN
from experiments.feedback.contact import Bench, compile_task
from experiments.common.policy import EARLY, HIGH, LOW, OUT, REFERENCE, Gains


# Each candidate sees identical resets. Small height variations during training
# are environment perturbations; the policy does not observe their values.
TRAINING = [(0, 0.), (1, 0.), (0, .15), (1, -.15)]


def init(model, logs):
    global bench
    bench = Bench(mj.MjModel.from_binary_path(str(model)), logs)


def sample(job):
    gains, reset = job
    return bench.run(gains, *reset)


def evaluate(pool, candidates, resets):
    jobs = [(g, r) for g in candidates for r in resets]
    results = iter(pool.map(sample, jobs))
    rows = []
    for gains in candidates:
        episodes = [next(results) for _ in resets]
        rewards = [e['reward'] for e in episodes]
        # Include the worst return to discourage sacrificing a hard scene.
        rows.append(dict(gains=asdict(gains), objective=float(.7*np.mean(rewards)+.3*min(rewards)),
                         episodes=episodes))
    return rows


def train(pool, folder, seed, generations, population, scene):
    rng = np.random.default_rng(seed)
    center = REFERENCE.vector()
    sigma = (HIGH-LOW)*.28
    history = []
    best = None
    for generation in range(generations):
        samples = rng.normal(center, sigma, size=(population, len(center))).clip(LOW, HIGH)
        samples[0] = center
        if generation == 0:
            samples[1] = EARLY.vector()
        rows = evaluate(pool, [Gains(*point.tolist()) for point in samples], TRAINING)
        history.append(rows)
        ranked = sorted(rows, key=lambda x: -x['objective'])
        if best is None or ranked[0]['objective'] > best['objective']:
            best = ranked[0]
        elite = np.array([Gains(**r['gains']).vector() for r in ranked[:max(2, population//4)]])
        center = elite.mean(axis=0).clip(LOW, HIGH)
        sigma = np.maximum(.7*elite.std(axis=0)+.3*sigma, .04*(HIGH-LOW))
        print(generation+1, 'best', best['objective'], best['gains'], 'peak N',
              [round(x['peak_N'], 3) for x in best['episodes']], flush=True)
        with (folder / f'generation_{generation:02d}.json').open('x') as out:
            json.dump(rows, out, indent=2, allow_nan=False)
    checkpoint = dict(**best, algorithm='CEM', mujoco=mj.__version__, scene=scene,
                      seed=seed, population=population, generations=generations,
                      logs=TRAIN, training=TRAINING, branches=sum(map(len, history))*len(TRAINING),
                      reference=history[0][0], early=history[0][1])
    with (folder/'policy.json').open('x') as out:
        json.dump(checkpoint, out, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT/'cem_1')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--generations', type=int, default=4)
    p.add_argument('--population', type=int, default=8)
    p.add_argument('--seed', type=int, default=2401)
    p.add_argument('--xml', type=Path, help='Use exported WBC task in the native MuJoCo 4 environment')
    p.add_argument('--validate', action='store_true', help='Only evaluate saved policy on separate recorded starts')
    args = p.parse_args()
    if args.generations < 1 or args.population < 4 or args.workers < 1:
        p.error('Positive generations/workers and population >= 4 required')
    scene = args.xml.name if args.xml else 'registered'
    if args.validate:
        config = json.loads((args.output/'policy.json').read_text())
        if config.get('scene', 'registered') != scene or config.get('mujoco', '3.11.0') != mj.__version__:
            raise ValueError('Use the same model and MuJoCo version as training')
        candidate = Gains.load(args.output/'policy.json')
        logs = sorted((NIGHT/'warp_9741').glob('*_stream_v1.npz'))
        if len(logs) != 9 or any(path.name in TRAIN for path in logs):
            raise ValueError('Expected nine distinct validation archives')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        logs = [NIGHT / p for p in TRAIN]
    with TemporaryDirectory() as work:
        model = Path(work)/'scene.mjb'
        task = mj.MjModel.from_xml_path(str(args.xml)) if args.xml else compile_task()
        mj.mj_saveModel(task, str(model))
        with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn'),
                                 initializer=init, initargs=(model, logs)) as pool:
            if args.validate:
                rows = evaluate(pool, [REFERENCE, EARLY, candidate], [(i, 0.) for i in range(len(logs))])
                result = dict(logs=[p.name for p in logs], controllers=rows)
                with (args.output/'validation.json').open('x') as out:
                    json.dump(result, out, indent=2, allow_nan=False)
                for name, row in zip(('observer', 'early', 'cem'), rows, strict=True):
                    episodes = row['episodes']
                    print(name, sum(x['valid_contact'] for x in episodes), '/', len(episodes),
                          'median peak', np.median([x['peak_N'] for x in episodes]))
            else:
                train(pool, args.output, args.seed, args.generations, args.population, scene)


if __name__ == '__main__':
    main()
