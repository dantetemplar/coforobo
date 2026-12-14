"""Short physical branches from a full pickup and transfer. No resets inside a scored episode."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.world.grind import CycleError
from experiments.common.controller import Controller
from experiments.common.demo import reset_scene
from experiments.common.powder import Batch, Powder
from experiments.common.proprio import Packet
from experiments.common.tamp_scene import TampCycle, scene
from experiments.common.tamp_teacher import grind_paths, supported, tamp_paths
from experiments.common.tool_geometry import load

STATE = mj.mjtState.mjSTATE_INTEGRATION


def prefix(folder, seed, profiles=None):
    folder.mkdir(exist_ok=False, parents=True)
    pose = reset_scene(seed)
    powder = Powder(Batch.sample(seed))
    grips = load(profiles) if profiles else {}
    model = scene(pose, powder=powder, refined=bool(grips))
    grind = grind_paths(model, grips.get('left'))
    name, first = next(grind)
    cycle = TampCycle(model, first[0], Controller(), powder=powder)
    start = first[0]
    from itertools import chain
    for stage in ('grind', 'tamp'):
        if stage == 'grind':
            blocks = chain([(name, first)], grind)
        else:
            blocks = tamp_paths(model, start, cycle.data, deeper=True, right=grips.get('right'))
            if grips:
                blocks = supported(model, cycle.data, blocks)
        for name, block in blocks:
            if name == 'stroke':
                if cycle.dose != 1 or powder.depth.any() or not cycle.returned:
                    raise CycleError('Invalid branch point')
                state = np.empty(mj.mj_stateSize(model, STATE))
                mj.mj_getState(model, cycle.data, state, STATE)
                with (folder/'branch.npz').open('xb') as f:
                    np.savez(f, pose=pose, commands=block, start=start, state=state, refined=bool(grips),
                             **{k: getattr(cycle.bus, k) for k in ('last_tau', 'last_acc', 'last_touch')})
                cycle.controller.history = cycle.controller.history[-400:]
                cycle.controller.save(folder/'recent.npz')
                return
            for goal in block:
                problem = cycle.step(goal)
                if problem:
                    raise CycleError(problem)
            start = block[-1]
            print(name, len(cycle.trace['ctrl']), flush=True)


def restore(model, init, recent, batch):
    powder = Powder(batch)
    cycle = TampCycle(model, init['start'], Controller(), powder=powder)
    mj.mj_setState(model, cycle.data, init['state'], STATE)
    cycle.returned = cycle.picked = True
    cycle.fill_steps, cycle.dose = 3500, 1.
    for key in ('last_tau', 'last_acc', 'last_touch'):
        setattr(cycle.bus, key, init[key].copy())
    # Warm up only internal filter state from real historical packets. Never
    # change the physical pose or skip sensor checks during a stroke.
    for i, desired in enumerate(recent['desired']):
        packet = Packet(**{k: recent[k][i] for k in Packet.__annotations__})
        cycle.controller.command(packet, desired, recent['speed'][i])
    cycle.controller.history.clear()
    return cycle


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('--profiles', type=Path)
    args = parser.parse_args()
    prefix(args.folder, args.seed, args.profiles)
