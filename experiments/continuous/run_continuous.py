"""One physical H2 rollout per request. World state is used by the plant/judge, not the actor."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.cell_view import Eyes
from experiments.continuous.continuous import Continuous
from experiments.common.held_press import HeldCell
from experiments.paired.paired_images import camera
from experiments.paired.paired_lift import issue, score, trace
from experiments.paired.paired_scene import EXPOSURE, look, station
from experiments.common.press_cell import Station
from experiments.continuous.stream_examples import poses


def domain(seed, index, paired):
    if paired:
        return station(seed, index)
    env = Station.draw(seed*100+index)
    pose = next(poses(seed*100+index))
    return replace(env, pose=tuple(pose)+env.pose[3:])


def command(actor, cell, eyes, seed, *, donor=None, replace_after=0, replace_until=100000, mute=None):
    t = len(cell.trace['ctrl'])
    cfg = cell.domain
    if cfg.rgb_lag_ms > 100:
        raise ValueError('Exposure not delivered')
    live = camera(eyes, cell.trace['qpos'][t-100], cell.powder, cfg, seed)
    rgb = donor if donor is not None and replace_after <= t < replace_until else live
    history = cell.controller.history
    last = len(history)-cfg.lag_ms
    packet = history[last][0]
    touch = np.mean([row[0].touch for row in history[last-39:last+1]], axis=0)
    # Diagnostic interventions affect only the BC input, never the servo.
    if mute == 'touch':
        touch = np.zeros_like(touch)
    elif mute == 'torque':
        packet = replace(packet, tau=np.zeros_like(packet.tau))
    elif mute is not None:
        raise ValueError('Unknown modality')
    goals = actor.act(rgb, packet, touch)
    return goals, live, rgb


def run(folder, path, seed, index, *, paired=False, blind=False, gpu=False, donor=None,
        replace_after=0, replace_until=100000, push=None, reflex=None, mute=None, prefix_from=None):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = domain(seed, index, paired)
    m, bed = cfg.build()
    intro = look(m)
    c = HeldCell(cfg, m, bed, intro[0])
    actor = Continuous(path, gpu=gpu, blind=blind)
    replacement = np.load(donor/'world.npz')['live'] if donor else None
    opening = None
    if prefix_from is not None:
        import json
        ref = json.loads((prefix_from/'result.json').read_text())
        if (not donor or blind or push or reflex or mute or replace_after not in range(700, 6900, 100)
                or ref['actor'] != digest(path) or ref['domain'] != json.loads(json.dumps(asdict(cfg)))
                or ref['donor'] or ref['blind'] or ref['push'] or ref['reflex'] or ref.get('mute')):
            raise ValueError('Expected matching clean reference prefix and substituted suffix')
        with np.load(prefix_from/'world.npz') as data:
            opening = data['live'][:(replace_after-600)//100]
        if len(opening)*100+600 != replace_after:
            raise ValueError('Incomplete reference prefix')
    eyes = Eyes(m)
    if reflex is not None:
        from experiments.feedback.air_feedback import Feedback
        correct = Feedback(np.load(reflex)['weights'])
        servo = c.command

        def corrected(desired, speed):
            value = servo(desired, speed)
            packet = c.controller.history[-1][0]
            return correct.apply(value, packet.touch[0], packet.tau[31:38])
        c.command = corrected
    failure = None
    live, frames = [], []
    initial = dict(seed=seed, index=index, paired=paired, blind=blind, domain=asdict(cfg),
                   actor=digest(path), donor=str(donor) if donor else None, replace_after=replace_after,
                   replace_until=replace_until, push=push, reflex=digest(reflex) if reflex else None, mute=mute)
    if prefix_from is not None:
        initial['prefix_from'] = str(prefix_from)
    save(folder/'initial.json', initial)
    try:
        issue(c, intro[:, c.pos])
        for k in range(63):
            substitute = replacement[min(k, len(replacement)-1)] if replacement is not None else None
            use_prefix = opening is not None and k < len(opening)
            goals, image, received = command(actor, c, eyes, cfg.seed+10000*k,
                                             donor=opening[k] if use_prefix else substitute,
                                             replace_after=0 if use_prefix else replace_after,
                                             replace_until=replace_until, mute=mute)
            live.append(image)
            frames.append(received)
            for goal in goals:
                i = len(c.trace['ctrl'])
                if push:
                    start, duration, fx, fy = push
                    c.data.xfrc_applied[m.body('basket').id, :2] = (fx, fy) if start <= i < start+duration else 0.
                q = np.zeros(m.nq)
                q[c.pos] = goal
                problem = c.step(q)
                if problem:
                    raise ValueError(problem)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        failure = str(error)
    finally:
        eyes.close()
    log = trace(c)
    result = score(log, failure)
    result.update(frames=len(frames), first_frame_ms=EXPOSURE)
    if actor.records:
        for key, array in zip(('raw_embedding','embedding','confidence','gain'), zip(*actor.records), strict=True):
            log[key] = np.asarray(array)
    if reflex is not None:
        log['feedback'] = np.asarray(correct.trace)
    with (folder/'world.npz').open('xb') as f:
        np.savez_compressed(f, **log, live=live, rgb=frames, desired=[h[6] for h in c.controller.history[:len(log['ctrl'])]],
                            end_qpos=c.data.qpos, end_qvel=c.data.qvel)
    save(folder/'result.json', {**initial, **result})
    print(folder, result, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('index', type=int)
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--blind', action='store_true')
    parser.add_argument('--mute', choices=['touch', 'torque'])
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--donor', type=Path)
    parser.add_argument('--prefix-from', type=Path)
    parser.add_argument('--replace-after', type=int, default=0)
    parser.add_argument('--replace-until', type=int, default=100000)
    parser.add_argument('--push', type=float, nargs=4)
    parser.add_argument('--reflex', type=Path)
    args = parser.parse_args()
    run(**vars(args))
