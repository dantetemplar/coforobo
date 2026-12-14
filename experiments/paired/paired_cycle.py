"""Transfer of a learned reset decision into the held IK cycle, not an end-to-end actor."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.held_press import HeldTamp, PLACE
from experiments.paired.paired_lift import expose
from experiments.paired.paired_policy import Policy
from experiments.paired.paired_scene import PREFIX, EXPOSURE, look, station
from experiments.tamping.run_tamp_fix import record

GRIP = (36.5, .012, 1.465, 1.432, 16., 55., .115)
PRESS = (90., .025, .09, .005, .35, .024)
PLACES = ((412, 48, -11.), (418, 52, -9.), (413, 52, -8.5), (417, 47, -11.5))


def run(root, folder, seed, route, target):
    cfg = station(seed, route)
    t = HeldTamp(cfg)
    folder.mkdir(parents=True, exist_ok=False)
    t.cell, state, rgb = expose(cfg, t.model, t.bed, cfg.seed)
    t.last = look(t.model)[-1]
    t.stages['look'] = 0
    actor = Policy(root/'actor.npz')
    logits = actor.logits(state, rgb)
    choice = int(logits.argmax())
    selected = np.load(root/'bank.npz')['goals'][choice]
    with (folder/'input.npz').open('xb') as f:
        np.savez_compressed(f, rgb=rgb, state=state, logits=logits)
    placement = (target[0]*.001, target[1]*.001, target[2], *PLACE[3:])
    failure = None
    try:
        for name, a, b in [('align', 0, 1600), ('approach', 1600, 3200), ('close', 3200, 3750),
                           ('grasp', 3750, 4400), ('pickup', 4400, 6150)]:
            commands = np.tile(t.last, (b-a, 1))
            commands[:, 7:52] = selected[a:b]
            t.execute(name, commands)
        if not t.cell.picked:
            raise ValueError('Student did not lift')
        # Only now enable the privileged teacher. Its old pickup is never executed.
        for key, block in t.early:
            if key == 'insert':
                u = np.minimum(1., np.arange(len(block))/800.)[:, None]
                block += (1-u*u*(3-2*u))*(t.last-block[0])
                t.execute(key, block)
                break
        t.run_to(t.early, 'withdraw')
        if not t.cell.returned:
            raise ValueError('No stable loaded return')
        t.place(*placement)
        t.cell.support_n = 6.
        t.pickup(*GRIP)
        t.press(*PRESS)
        t.put_back()
    except (ValueError, RuntimeError, FloatingPointError) as error:
        failure = str(error)
    return record(t, folder, failure, GRIP, PRESS, False, False, placement,
                  operator=dict(source='paired-rgb-then-held-ik', action=choice, capture_ms=EXPOSURE,
                                decision_ms=PREFIX, path_samples=len(selected), actor=digest(root/'actor.npz')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('route', type=int)
    p.add_argument('place', type=int, choices=range(len(PLACES)))
    args = p.parse_args()
    result = run(args.root, args.folder, args.seed, args.route, PLACES[args.place])
    print(result)
    raise SystemExit(0 if result['success'] else 1)
