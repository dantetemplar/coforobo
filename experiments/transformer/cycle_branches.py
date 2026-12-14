"""One 500 ms action of the shared BC model in each of three physical contact tasks.

The judge chooses a real pre-contact state offline. Only the recorded causal
input (or its paired visual ablation) reaches the policy, never the offset.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from experiments.common.cell_teacher import save
from experiments.transformer.cycle_transformer import Whole, example, paths, intervention
from experiments.common.held_press import HeldCell
from experiments.common.press_cell import Station
from experiments.common.proprio import Packet


def branch(model, cfg, w, signals, tick, commands, task):
    from experiments.common.press_cell import Grounds
    m = model
    bed = Grounds(cfg.batch)
    q = w['qpos'][tick]
    c = HeldCell(cfg, m, bed, q)
    c.data.qpos[:] = q
    c.data.qvel[:] = w['qvel'][tick]
    c.data.ctrl[:] = w['ctrl'][tick-1]
    c.data.time = .001*tick
    c.prev = signals['desired'][tick-1].copy()
    c.picked = True
    if task == 'tamp':
        c.returned = c.free_left = True
        c.dose, c.fill_steps = 1., 3500
        bed.fill, bed.lost, bed.h = 1., float(w['spill']), w['loose'].copy()
        bed.update_heights()
        bed.depth, bed.bound = w['depth'][tick].copy(), True
        c.payload()
    for i in range(tick-400, tick):
        p = Packet(**{k: signals[k][i] for k in Packet.__annotations__})
        c.controller.command(p, signals['desired'][i], signals['speed'][i])
    c.controller.history.clear()
    c.bus.last_tau = signals['tau'][tick].copy()
    c.bus.last_acc = signals['imu'][tick, :, 7:].copy()
    c.bus.last_touch = signals['touch'][tick].copy()
    failure = None
    try:
        for u in commands:
            goal = np.zeros(m.nq)
            goal[c.pos] = u
            failure = c.step(goal)
            if failure:
                break
    except (ValueError, RuntimeError, FloatingPointError) as e:
        failure = str(e)
    t = c.trace
    n = len(t['ctrl'])
    window = slice(-100, None)
    fork = np.asarray(t['fork_n'])
    load = np.asarray(t['tool_forces'])
    depth_mm = 1000*float(bed.depth.mean()-w['depth'][tick].mean())
    success = n == 500 and not failure
    if task == 'fork':
        success = success and np.all(fork[window] > .25) and np.all(np.linalg.norm(
            np.asarray(t['basket_xyz'])[window]-c.data.site('dose_target').xpos, axis=1) < .006)
    elif task == 'button':
        success = success and c.fill_steps > 0
    else:
        success = success and depth_mm > 0. and np.max(load[:, 2, 2]) > 50. and np.all(
            np.asarray(t['heel_n']) > .1) and np.all(np.asarray(t['base_n']) > .5)
    return dict(local_success=bool(success), refusal=failure, steps=n, fork_peak_N=float(fork.max(initial=0.)),
                button_mm=float(np.max(t['travel'], initial=0.)*1000), dose_started=task=='button' and bool(c.fill_steps),
                press_peak_N=float(load[:, 2, 2].max()) if n else 0., settlement_mm=depth_mm)


def run(root, dest):
    torch.set_num_threads(1)
    model = Whole().eval()
    model.load_state_dict(torch.load(dest/'whole.pt', map_location='cpu', weights_only=True))
    index = json.loads((root/'index.json').read_text())
    rows = [r for r in index['episodes'] if r['split'] == 'validation']
    cases = [example(root, r) for r in rows]
    results = []
    for r, (xx, _, times, info) in zip(rows, cases, strict=True):
        folder = paths(root, r)
        stats = json.loads((folder/'result.json').read_text())
        with np.load(folder/'world.npz') as data, np.load(folder/'telemetry.npz') as telemetry:
            w = {k: data[k] for k in ('qpos','qvel','ctrl','depth','loose','spill')}
            signals = {k: telemetry[k] for k in (*Packet.__annotations__, 'desired','speed')}
        cfg = Station.from_record(info['domain'])
        m, _ = cfg.build()
        basket = m.body('basket')
        empty = (basket.mass.copy(), basket.ipos.copy(), basket.inertia.copy())
        donor = next(other for other in cases if other[3]['domain']['seed'] != cfg.seed)
        for task, key, moment in [('fork','seat',info['stages']['seat']),
                                  ('button','push',info['stages']['push']+250),
                                  ('tamp','press',stats['peak_ms']-410)]:
            i = int(np.argmin(abs(times-moment)))
            t = int(times[i])
            shifted = intervention(xx, donor[0], np.searchsorted(times, info['stages'][key]),
                                   np.searchsorted(donor[2], donor[3]['stages'][key]))
            reference = signals['desired'][t:t+500]
            item = dict(seed=cfg.seed, source=r['source'], task=task, tick=t)
            for name, obs in [('teacher', None), ('normal', xx[i]), ('swapped', shifted[i])]:
                if obs is None:
                    commands = reference
                else:
                    with torch.no_grad():
                        delta = model(obs[None])[0].numpy()
                    offsets = CubicSpline([0., .1, .3, .5], np.vstack([np.zeros(45), delta]))(np.arange(1,501)*.001)
                    commands = obs[-1, 663:708].numpy()+offsets
                    commands = np.clip(commands, *m.actuator_ctrlrange.T)
                # Fresh model mass and inertia for each tamp branch.
                if task == 'tamp':
                    basket.mass[:], basket.ipos[:], basket.inertia[:] = empty
                item[name] = branch(m, cfg, w, signals, t, commands, task)
                item[name]['command_mae_mrad'] = float(1000*abs(commands-reference).mean())
            results.append(item)
            print(cfg.seed, task, [item[k]['local_success'] for k in ('teacher','normal','swapped')], flush=True)
    save(dest/'branches.json', results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    args = p.parse_args()
    run(args.root, args.dest)
