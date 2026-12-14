"""One autonomous whole-body BC attempt. No IK, expert goals or fallback."""
import argparse
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import Dino, digest
from experiments.common.cell_env import Environment
from experiments.common.cell_teacher import save
from experiments.transformer.cycle_transformer import Whole, LAGS
from experiments.common.held_press import HeldCell, VERSION as HELD
from experiments.common.press_cell import Station
from experiments.spatial.spatial_features import project, resize_pair
from experiments.tamping.check_tamp_fix import assess


class WholeEnv(Environment):
    domain_type = Station
    plant = HeldCell
    horizon = 70000

    def evaluate(self):
        c = self._cell
        if self.failure or not c.return_tick or not c.powder.bound:
            return dict(success=False, samples=self._tick, failure=self.failure or 'Incomplete')
        w = {k: np.asarray(v) for k, v in c.trace.items()}
        w.update(spill=c.powder.lost, final_surface=c.powder.surface(), density=c.powder.density, loose=c.powder.h)
        return assess(w, dict(domain=asdict(c.domain), holder_mode=HELD,
                              bulk=c.powder.bulk, return_tick=c.return_tick))


class Policy:
    def __init__(self, path, limits, gpu):
        self.net = Whole().eval()
        self.net.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        self.encoder = Dino()
        if gpu:
            self.encoder.accelerate(graph=False)
        self.history = deque(maxlen=int(max(LAGS))+1)
        self.limits = limits

    @torch.no_grad()
    def act(self, obs):
        visual = project(self.encoder, [resize_pair(obs['rgb'])])[0]
        state = np.r_[obs['sensors'][[0, 5, 9]].ravel(), obs['previous'], visual].astype('f')
        self.history.append(state)
        past = np.stack([self.history[max(-len(self.history), -1-lag)] for lag in LAGS])
        delta = self.net(torch.from_numpy(past[None]))[0].numpy()
        spline = CubicSpline([0., .1, .3, .5], np.vstack([np.zeros(45), delta]))
        targets = obs['previous']+spline(np.arange(1,101)*.001)
        return np.clip(targets, *self.limits.T)


def run(folder, path, seed, gpu):
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with WholeEnv(seed) as env:
        c = env._cell
        actor = Policy(path, c.model.actuator_ctrlrange.copy(), gpu)
        save(folder/'initial.json', dict(domain=asdict(c.domain), actor=digest(path)))
        obs = env.observe()
        decisions = 0
        try:
            while obs['rgb'] is None and not env.failure:
                obs = env.step(obs['previous'])
            while not env.failure and env._tick < 65000:
                goals = actor.act(obs)
                obs = env.step(goals)
                decisions += 1
        except (ValueError, RuntimeError, FloatingPointError) as error:
            env.failure = str(error)
        result = env.evaluate()
        result.update(decisions=decisions, lifted=bool(c.picked), dose=c.dose,
                      max_lift_mm=float((np.max(np.asarray(c.trace['qpos'])[:, 55])-c.floor_z)*1000))
        save(folder/'result.json', result)
        n = len(c.trace['ctrl'])
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f, **{k: np.asarray(v[:n]) for k, v in c.trace.items()},
                                desired=np.stack([h[6] for h in c.controller.history[:n]]))
        print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('path', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--gpu', action='store_true')
    run(**vars(p.parse_args()))
