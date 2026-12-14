"""Offline supervision: render randomized stereo sequences, label with expert motor PCs only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import crop
from coforobo.perception.head_camera import ROWS, COLS
from coforobo.policies.run_dino import stereo
from coforobo.policies.train_dino import demonstrations
from experiments.common.policy import OUT
from experiments.common.replay_sensors import scene

FOLDER = OUT/'student_01'
# No final-test trials or ablation runs. Split *whole motion sources* before rendering.
TRAIN = ('station_652017/00_live', 'station_652017/00_static', 'station_652017/01_live',
         'station_652017/01_static', 'grip_608131/tactile', 'grip_608131/clean',
         'barista_v2/push', 'feedback/study_34265/02_push_fusion')
VALID = ('feedback/study_34265/01_push_fusion', 'feedback/study_34265/00_stationary_fusion')


def history(source):
    with np.load(OUT/source/'world.npz') as w:
        if bool(w['interrupted']):
            raise ValueError('Expected successful full history')
        indices = np.flatnonzero(~w.get('waiting', np.zeros(282, bool)))[::12][:23]*100
        return w['qpos'][indices]


def collect(job):
    path, source, ids, seed, scenes, targets = job
    rng = np.random.default_rng(seed)
    q = history(source)
    m = scene(moving=True)
    d = mj.MjData(m)
    origin = d.mocap_pos[0, :2].copy()
    commands, images, joints = [], [], []
    with mj.Renderer(m, height=ROWS, width=COLS) as camera:
        for i in ids:
            # Independently randomize endpoints and onset, including static scenes.
            k = rng.integers(len(scenes))
            begin = rng.uniform(1.1, 6.4)
            width = rng.uniform(.25, 1.3)
            mix = np.clip((np.arange(len(q))-begin)/width, 0., 1.)[:, None]
            mix = mix*mix*(3-2*mix) if rng.random() < .72 else np.zeros_like(mix)
            offsets = scenes[i]+mix*(scenes[k]-scenes[i])
            codes = targets[i]+mix*(targets[k]-targets[i])
            frames = []
            for pose, xy in zip(q, offsets, strict=True):
                d.qpos[:] = pose
                d.mocap_pos[0, :2] = origin+xy
                mj.mj_forward(m, d)
                frames.append(crop(stereo(camera, d)).mean(-1).astype(np.uint8))
            images.append(frames)
            commands.append(codes)
            joints.append(q[:, 7:52])
    with path.open('xb') as f:
        np.savez_compressed(f, rgb=images, codes=np.float32(commands), joints=np.float32(joints),
                            source=source, ids=ids, seed=seed)
    print(path, len(ids), flush=True)


def practice(job):
    from experiments.common.feedback_trial import trial
    from experiments.feedback.grasp import HandFault, ConfirmGrip
    root, i, start, end = job
    name = f'demo_{i}'
    result = trial((root, i, 'stationary', True, name), seed=127341, gate=ConfirmGrip(),
                   fault=HandFault(start, end))
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER/'data')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--hands', action='store_true')
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    if args.hands:
        intervals = [(4600, 5265), (4750, 5660), (4550, 5420), (4700, 5510), (4750, 5390), (4650, 5640)]
        with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
            list(pool.map(practice, [(args.folder, i, *pair) for i, pair in enumerate(intervals)]))
        return
    codes = demonstrations()[0][:, 4:]
    with np.load(OUT.parent/'policy/policy_images.npz') as w:
        xy = w['labels'][:, 3:]
    jobs = []
    for tag, split, histories, count in [('train', slice(0, 1568), TRAIN, 48), ('valid', slice(1568, None), VALID, 32)]:
        ids = np.random.default_rng(814028).permutation(len(codes[split]))
        for i, source in enumerate(histories):
            jobs.append((args.folder/f'{tag}_{i}.npz', source, ids[count*i:count*(i+1)],
                         351008+len(jobs), xy[split], codes[split]))
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(collect, jobs))


if __name__ == '__main__':
    main()
