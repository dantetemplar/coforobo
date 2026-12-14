"""Offline visual training for the H2 fisheye camera (h2-fisheye-1).

collect: the same 576 synthetic reset scenes and reference robot poses as
         bare_sight, rendered by the fisheye sensor model.
fit:     all three fixed-window visual motor codes on those images (the
         pinhole vision2 refit only window 0; windows 1-2 came from visual1).
pairs:   run-lamp on/off counterfactual pairs from development episodes
         (no coffee bed, same robot pose), for the frozen lamp CNN.
machine: train that CNN with the unchanged machine_train objective.
Seeds and targets are training rows only; the last 64 scenes validate.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import SHA256, Dino, digest
from coforobo.world.pickup_bc import place
from experiments.perception import fisheye
from experiments.common.bare import BareStation, rest_pose
from experiments.common.cell_teacher import save
from experiments.perception.fisheye_sight import VERSION, WINDOWS, features, region
from experiments.transformer.sight_enrich import references
from experiments.stable.stable_sight import WIDTHS, patches
from experiments.stable.train_stable_sight import compress, error, metric


def load_json(path):
    return json.loads(path.read_text())


def collect(root, dest, index):
    dest.mkdir(exist_ok=False, parents=True)
    with np.load(root/f'shard{index}/examples.npz') as data:
        seeds = data['seeds']
    if max(seeds) >= 10**9:
        raise ValueError('Reserved seed')
    cfg = BareStation.draw(int(seeds[0]))
    m, bed = cfg.build()
    refs = references(root)
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba, m.geom('handle').rgba, m.geom('counter').rgba]
    neutral = [v[:3].copy()/(cfg.tint[::-1] if i == 2 else cfg.tint) for i, v in enumerate(colors)]
    eyes = fisheye.Eyes(m)
    rows = []
    try:
        for seed in seeds:
            scene = BareStation.draw(int(seed))
            place(m, scene.pose[:3])
            m.qpos0[53:60] = rest_pose(m)
            m.qpos0[60:62] = scene.park
            m.body('grinder').pos[:2] = [.416, .265]+np.asarray(scene.pose[3:])
            m.light_diffuse[:] = light*scene.light
            for i, v in enumerate(colors):
                v[:3] = neutral[i]*(scene.tint[::-1] if i == 2 else scene.tint)
            noise = np.random.default_rng([seed, 385])
            ref = refs[noise.integers(len(refs))]
            frames = []
            for k, robot in enumerate(ref):
                q = m.qpos0.copy()
                q[:52] = robot
                if k:
                    q[:2] += noise.normal(0., .00005, 2)
                    q[22:24] += noise.normal(0., .00015, 2)
                frames.append(eyes.frame(q, bed.surface(), 0., 100*k, scene.noise, noise))
            rows.append(frames)
            if len(rows) % 32 == 0:
                print(index, len(rows), flush=True)
    finally:
        eyes.close()
    with (dest/'images.npz').open('xb') as f:
        np.savez_compressed(f, rgb=rows, seeds=seeds, camera=VERSION)


def targets(root):
    """Teacher arm targets per scene for the three codes (as train_stable_sight)."""
    poses, keys = [], []
    for i in range(5):
        with np.load(root/f'shard{i}/examples.npz') as data:
            y = data['goals']
            poses.append(np.stack([y[:, 320, 17:24], y[:, 1190, 17:24], data['right']], axis=1))
            keys.extend(data['seeds'].tolist())
    return np.vstack(poses), keys


def fit_region(index, train, rgb, z, codes, basis):
    n = train*5
    width = WIDTHS[index]
    goal = np.repeat(codes[:train], 5, axis=0)
    fine, coarse = features(rgb, z, index)
    mu = np.hstack((fine[:n].mean(0), coarse[:n].mean(0)))
    x = np.hstack((fine, coarse))-mu
    norm = np.array([np.linalg.norm(t[:n])/np.sqrt(n) for t in (x[:, :fine.shape[1]], x[:, fine.shape[1]:])])
    validation = (codes[train:], basis)
    best, rows = None, []
    for gain in (.08, .3):
        scale = np.repeat([1./norm[0], gain/norm[1]], [fine.shape[1], coarse.shape[1]]).astype('f')
        f = x*scale
        gram = (f[:n] @ f[:n].T).astype(float)
        test = (f[n:] @ f[:n].T).astype(float)
        for penalty in (.01, .001, .0001):
            alpha = np.linalg.solve(gram+np.eye(n)*penalty, goal)
            pred = (test @ alpha).reshape(-1, 5, width)
            objective = np.mean(np.square(pred.mean(1)-validation[0]))
            rows.append(dict(dino_gain=gain, ridge=penalty, mse=float(objective),
                             mean5=error(pred.mean(1), validation, width), first=error(pred[:, 0], validation, width)))
            if best is None or objective < best[0]:
                w = ((f[:n].T @ alpha)*scale[:, None]).astype('f')
                best = (objective, w, len(rows)-1)
    _, w, selected = best
    return mu, w, dict(selected=selected, best=rows[selected], candidates=rows)


def fit(root, folder, dest, gpu):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=False, parents=True)
    with np.load(root/'visual1/supervision.npz') as w:
        latent, n, seeds = w['latent'], int(w['train']), w['seeds']
    images, keys = [], []
    for i in range(5):
        with np.load(folder/f'eyes{i}/images.npz') as w:
            if str(w['camera']) != VERSION:
                raise ValueError('Different camera')
            images.append(w['rgb'])
            keys.extend(w['seeds'])
    poses, order = targets(root)
    np.testing.assert_array_equal(keys, seeds)
    np.testing.assert_array_equal(order, seeds)
    if n != 512 or len(set(keys)) != 576 or max(keys) >= 10**9:
        raise ValueError('Unexpected split')
    m = mj.MjModel.from_xml_path(str(root.parent.parent/'wbc_pickup_h2.xml'))
    rgb = np.vstack(images).reshape(-1, 2, *fisheye.SHAPE, 3)
    encoder = Dino()
    if gpu:
        encoder.accelerate(graph=False)
    z = np.concatenate([patches(encoder, rgb[k:k+8]) for k in range(0, len(rgb), 8)])
    params, reports, start = dict(dino=SHA256), [], 0
    for i, width in enumerate(WIDTHS):
        code, basis = compress(metric(m, i, poses[:, i]), n, width)
        signs = np.sign((code[:n]*latent[:n, start:start+width]).sum(0))
        code, basis = code*signs, basis*signs
        # The actor's motor field is indexed by exactly these coordinates.
        np.testing.assert_allclose(code, latent[:, start:start+width], atol=1.e-7)
        mu, w, report = fit_region(i, n, rgb, z, code, basis)
        params[f'mean{i}'], params[f'w{i}'] = mu, w
        reports.append(report)
        print(i, report['best']['mean5'], flush=True)
        start += width
    with (dest/'visual.npz').open('xb') as f:
        np.savez_compressed(f, **params)
    save(dest/'fit.json', dict(camera=VERSION, windows=WINDOWS, train=n, validation=len(keys)-n,
                               scope='synthetic validation scenes; not physical tests', regions=reports,
                               images=[digest(folder/f'eyes{i}/images.npz') for i in range(5)],
                               visual=digest(dest/'visual.npz')))


def pairs(source, dest, continuation=None):
    """Lamp on/off pairs at poses of one development episode (stationary robot).

    With a continuation, also at its turn/landing poses, where the left arm
    can occlude the lamp window (lamp off in reality; both states rendered).
    """
    info = json.loads((source/'initial.json').read_text())
    cfg = BareStation.draw(info['domain']['seed'])
    if cfg.seed >= 10**9 or info['domain'] != json.loads(json.dumps(info['domain'])):
        raise ValueError('Reserved evaluation scene')
    with np.load(source/'world.npz') as data:
        q, dose = data['qpos'], data['dose']
    m, bed = cfg.build()
    eyes = fisheye.Eyes(m)
    rng = np.random.default_rng([cfg.seed, 6732])
    try:
        options = []
        for value in (1., .98):
            eyes.view.set(m, bed.surface(), value, 0)
            options.append(m.geom('run_lamp').rgba.copy())
        end = min(len(q), 28000)
        indices = np.r_[np.arange(0, 15000, 600), np.arange(15000, 20800, 100), np.arange(20800, end, 600)]
        poses = [q[t] for t in indices]
        extra = 0
        if continuation is not None:
            if load_json(continuation/'source.json')['source'] != str(source):
                raise ValueError('Continuation of another episode')
            with np.load(continuation/'world.npz') as data:
                later = data['qpos'][::200]
            poses += list(later)
            extra = len(later)
            indices = np.r_[indices, len(q)+np.arange(extra)*200]
        samples = []
        for t, base in zip(indices, poses):
            pose = base.copy()
            pose[22:24] += rng.normal(0., .004, 2)
            pair = [region(eyes.frame(pose, bed.surface(), 0., int(t), cfg.noise,
                                      np.random.default_rng([cfg.seed, 235, int(t)]), lamp=color))
                    for color in options]
            samples.append(pair)
    finally:
        eyes.close()
    images = np.stack(samples)
    within = indices[:len(indices)-extra]
    active = np.r_[(dose[within-1] > 0.) & (dose[within-1] < 1.), np.zeros(extra, bool)]
    with dest.open('xb') as f:
        np.savez_compressed(f, pairs=images, seed=cfg.seed, exposure=indices, active=active, camera=VERSION,
                            source=str(source), world=digest(source/'world.npz'))
    delta = abs(images[:, 0].astype(int)-images[:, 1]).sum(axis=(1, 2, 3, 4))
    print(cfg.seed, len(images), np.percentile(delta, [0, 50, 100]), flush=True)


def machine(folder, gpu):
    from experiments.stable.machine_train import images
    torch.manual_seed(52731)
    np.random.seed(52731)
    for i in range(4):
        with np.load(folder/f'{i}.npz') as data:
            if str(data['camera']) != VERSION:
                raise ValueError('Different camera')
    net, samples = images(folder, 'cuda' if gpu else 'cpu')
    with (folder/'machine.pt').open('xb') as f:
        torch.save(dict(camera=VERSION, machine={k: v.cpu() for k, v in net.state_dict().items()}), f)
    gaps = []
    for s in samples:
        gaps.append(int(len(s)))
    save(folder/'machine.json', dict(camera=VERSION, pairs=[digest(folder/f'{i}.npz') for i in range(4)],
                                     weights=digest(folder/'machine.pt'), counts=gaps))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    a = sub.add_parser('collect')
    a.add_argument('root', type=Path)
    a.add_argument('folder', type=Path)
    a.add_argument('index', type=int, choices=range(5))
    b = sub.add_parser('fit')
    for k in ('root', 'folder', 'dest'):
        b.add_argument(k, type=Path)
    b.add_argument('--gpu', action='store_true')
    c = sub.add_parser('pairs')
    c.add_argument('source', type=Path)
    c.add_argument('dest', type=Path)
    c.add_argument('--continuation', type=Path)
    d = sub.add_parser('machine')
    d.add_argument('folder', type=Path)
    d.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    if args.task == 'collect':
        collect(args.root, args.folder/f'eyes{args.index}', args.index)
    elif args.task == 'fit':
        fit(args.root, args.folder, args.dest, args.gpu)
    elif args.task == 'pairs':
        pairs(args.source, args.dest, args.continuation)
    else:
        machine(args.folder, args.gpu)
