"""One autonomous development trial. Only the full 600-query experiment scores a cycle."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.stable.late_score import grinding, score
from experiments.common.cell_teacher import save
from experiments.tamping.run_whole import WholeEnv
from experiments.stable.stable_actor import Actor
from experiments.stable.stable_sight import crop


def run(folder, path, visual, seed, gpu, decisions=282, *, probe=None, wrist=None, hand=None):
    requested = decisions-(0 if probe is None else probe.extra)
    full = requested==600
    if not 0 <= seed < 1000000000 or not (full or requested in range(1,427)):
        raise ValueError('Expected development prefix or full attempt')
    folder.mkdir(exist_ok=False,parents=True)
    with WholeEnv(seed) as env:
        c = env._cell
        if c.support_n:
            raise ValueError('Forbidden teacher controller')
        actor = Actor(path,visual,c.model.actuator_ctrlrange,gpu=gpu)
        diagnostic = {} if probe is None else probe.install(env)
        if hand and not wrist:
            raise ValueError('Right-hand study requires the paired left controller')
        if wrist:
            from experiments.grip.loaded_servo import install
            nominal = install(c,wrist,hand=hand)
            diagnostic['wrist'] = digest(wrist)
            if hand:
                diagnostic['hand'] = digest(hand)
        if full:
            from experiments.common.stable_score import cycle, surfaces
            from experiments.common.held_press import VERSION as HELD
            from experiments.common.press_cell import VERSION
            import mujoco as mj
            if actor.axes!=29:
                raise ValueError('Full trial requires waist and both hands')
            diagnostic.update(environment=VERSION,holder_mode=HELD,bulk=c.powder.bulk,mujoco=mj.__version__)
        save(folder/'initial.json',dict(domain=asdict(c.domain),actor=digest(path),visual=digest(visual),
                                        requested=decisions,scope='full-development' if full else 'prefix-only',
                                        **diagnostic))
        obs = env.observe()
        sensors, frames, previous, ticks = [], [], [], []
        try:
            while obs['rgb'] is None and not env.failure:
                obs = env.step(obs['previous'])
            for i in range(decisions):
                if env.failure:
                    break
                if probe is not None:
                    obs = probe.receive(obs,env._tick)
                ticks.append(env._tick)
                previous.append(obs['previous'])
                sensors.append(obs['sensors'])
                frames.append(crop(obs['rgb']))
                obs = env.step(actor.act(obs))
                if i%50==0:
                    print('queries',i+1,flush=True)
        except (ValueError,RuntimeError,FloatingPointError) as e:
            env.failure = str(e)
        n = len(c.trace['ctrl'])
        w = {k:np.asarray(v[:n]) for k,v in c.trace.items()}
        if requested>282:
            w.update(fields=np.asarray(c.fields),spill=c.powder.lost)
        if full:
            w.update(surfaces(c.powder))
        if wrist:
            w['nominal'] = np.asarray(nominal[:n])
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f, **w, end_qpos=c.data.qpos, end_qvel=c.data.qvel,
                                desired=np.asarray([h[6] for h in c.controller.history[:n]]))
        extra = {key:np.asarray([row[key] for row in actor.diagnostics])
                 for key in ('raw','estimate','precision','gain','min_activation','shift')}
        with (folder/'observations.npz').open('xb') as f:
            np.savez_compressed(f,ticks=ticks,previous=previous,sensors=sensors,rgb=frames,**extra)
        if hand:
            # Keep raw packets for independent sensor-to-residual replay and
            # later local training, including refused attempts.
            from experiments.common.proprio import Packet
            with (folder/'packets.npz').open('xb') as f:
                np.savez_compressed(f,**{k:np.stack([getattr(h[0],k) for h in c.controller.history[:n]])
                                        for k in Packet.__annotations__})
        stats = dict(samples=n, failure=env.failure, queries=len(ticks),picked=bool(c.picked),dose=float(c.dose),
                     returned=bool(c.returned),max_lift_mm=float((w['qpos'][:,55]-c.floor_z).max()*1000),
                     max_fork_N=float(w['fork_n'].max()), grip_peak_N=float(w['grip_n'].sum(1).max()),
                     button_mm=float(w['travel'].max()*1000),max_shift=float(extra['shift'].max(initial=0.)))
        if requested>282:
            stats['return_tick'] = c.return_tick
        print(stats,flush=True)
        save(folder/'prefix.json',stats)
        result = grinding(w,c.domain,env.failure,stats.get('return_tick'))
        save(folder/'grinding.json',result)
        print('grinding',result['task_success'],result.get('failure'),flush=True)
        if full:
            result,lifted = cycle(w,c.domain,env.failure,c.return_tick,c.powder.bulk)
            save(folder/'result.json',result)
            save(folder/'lift.json',lifted)
            print('full',result['success'],result.get('failure'),result.get('peak_N'),flush=True)
        elif requested>282:
            lifted = score(w,c.domain,env.failure,c.return_tick)
            save(folder/'lift.json',lifted)
            print(lifted,flush=True)
        return stats


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','path','visual'):
        p.add_argument(key,type=Path)
    p.add_argument('seed',type=int)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--wrist',type=Path)
    p.add_argument('--hand',type=Path)
    p.add_argument('--decisions',type=int,default=282)
    run(**vars(p.parse_args()))
