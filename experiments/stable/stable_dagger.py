"""Offline teacher queries from autonomous states after lift. Never an autonomous success.

Reproduce the learner prefix, including the controller and powder transport.
Continue the same physical cell with the privileged HeldTamp expert. Save
both failures and successes, with an explicit supervision boundary.
"""
import argparse
import json
from pathlib import Path

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldTamp, PLACE
from experiments.common.press_cell import Station
from experiments.tamping.run_tamp_fix import record
from experiments.common.stable_physics import replay


def collect(source, folder):
    info = json.loads((source/'initial.json').read_text())
    stats = json.loads((source/'lift.json').read_text())
    cfg = Station.from_record(info['domain'])
    if (cfg.seed>=1000000000 or 'intervention' in info or not stats['through_lift'] or
            info['requested']!=426 or info['scope']!='prefix-only'):
        raise ValueError('Require a successful, ordinary development lift')
    folder.mkdir(exist_ok=False,parents=True)
    t = HeldTamp(cfg)
    evidence = replay(source,plant=t.cell)
    save(folder/'prefix_replay.json',evidence)
    c = t.cell
    if not c.returned or c.support_n or not c.free_left or c.dose!=1. or t.bed.depth.any():
        raise ValueError('Invalid supervision boundary')
    boundary = t.tick
    t.last = t.model.qpos0.copy()
    t.last[c.pos] = c.prev
    t.spread = dict(before_mm=stats['before_mm'],after_mm=stats['after_mm'])
    grip = (36.5,.012,1.465,1.432,16.,55.,.115)
    press = (90.,.025,.09,.005,.35,.024)
    failure = None
    try:
        # Reconstruct the expert's geometry for future park targets. Do NOT
        # execute any approach, grasp, corrective reseating or extra lift here.
        t.plan_reach(*grip[:5])
        t.lift[:,45:52] = t.closed
        c.support_n = 6.
        t.transfer(*grip[5:])
        t.press(*press)
        t.put_back()
    except (ValueError,RuntimeError,FloatingPointError) as error:
        failure = str(error)
    provenance = dict(source='offline-expert-continuation-only',prefix=str(source),
                      actor=info['actor'],record=digest(source/'world.npz'),
                      teacher_from_ms=boundary,autonomous_cycle=False)
    return record(t,folder,failure,grip,press,False,False,PLACE,operator=provenance)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('folder',type=Path)
    collect(**vars(p.parse_args()))
