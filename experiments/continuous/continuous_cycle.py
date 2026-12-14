"""Transfer test: live neural pickup followed by an explicitly privileged teacher."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_view import Eyes
from experiments.continuous.continuous import Continuous
from experiments.common.held_press import HeldCell, HeldTamp, PLACE
from experiments.paired.paired_cycle import GRIP, PRESS
from experiments.paired.paired_lift import issue, score, trace
from experiments.paired.paired_scene import look, PREFIX
from experiments.continuous.run_continuous import domain, command
from experiments.tamping.run_tamp_fix import record


def run(folder, path, seed, index, gpu):
    cfg = domain(seed, index, False)
    folder.mkdir(exist_ok=False, parents=True)
    teacher = HeldTamp(cfg)
    m, bed = teacher.model, teacher.bed
    start = look(m)
    teacher.cell = cell = HeldCell(cfg, m, bed, start[0])
    actor = Continuous(path, gpu=gpu)
    failure = None
    rgb = []
    try:
        issue(cell, start[:, cell.pos])
        eyes = Eyes(m)
        try:
            for k in range(63):
                goals, live, _ = command(actor, cell, eyes, cfg.seed+10000*k)
                rgb.append(live)
                issue(cell, goals)
        finally:
            eyes.close()
        judgment = score(trace(cell))
        if not judgment['success']:
            raise ValueError(judgment['failure'])
        teacher.stages.update(look=0, neural=PREFIX)
        teacher.last = start[-1].copy()
        teacher.last[cell.pos] = actor.last
        # All subsequent actions are from the teacher, never reported as neural.
        for name, block in teacher.early:
            if name == 'insert':
                u = np.minimum(1., np.arange(len(block))/1200.)[:, None]
                block += (1-u*u*(3-2*u))*(teacher.last-block[0])
                teacher.execute(name, block)
                break
        teacher.run_to(teacher.early, 'withdraw')
        if not cell.returned:
            raise ValueError('No stable loaded return')
        teacher.place(*PLACE)
        cell.support_n = 6.
        teacher.pickup(*GRIP)
        teacher.press(*PRESS)
        teacher.put_back()
    except (ValueError, RuntimeError, FloatingPointError) as error:
        failure = str(error)
    with (folder/'input.npz').open('xb') as f:
        np.savez_compressed(f, rgb=rgb, desired=np.asarray([h[6] for h in cell.controller.history[PREFIX:6900]]))
    return record(teacher, folder, failure, GRIP, PRESS, False, False, PLACE,
                  operator=dict(source='continuous-then-held-ik', actor=digest(path), frames=len(rgb),
                                seed=seed, index=index, first_decision_ms=PREFIX, transfer_ms=6900))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('path', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('index', type=int)
    parser.add_argument('--gpu', action='store_true')
    result = run(**vars(parser.parse_args()))
    print(result)
    raise SystemExit(0 if result['success'] else 1)
