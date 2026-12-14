"""One ordinary fresh native H2 trial with continuous field5 + frozen PPO.

The nominal policy keeps its own previous command. Measured sensors reflect
all executed corrections. No training resets, critic, phase logic or teacher.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareEnv,VERSION
from experiments.bare.bare_residual import PERIOD,Residual,load_motor
from experiments.bare.bare_fast import Fast,load_fast,PERIOD as FAST_PERIOD
from experiments.bare.bare_turn import evaluate
from experiments.common.cell_teacher import save
from experiments.stable.stable_actor import Actor
from experiments.common.stable_review import load
from experiments.stable.stable_sight import crop


def policies(root,base,experiment):
    plan = load(root/'plan.json')
    model,visual = base/'field5/actor.pt',base/'vision2/visual.npz'
    weights = experiment/f"motor{plan['frozen_update']:03}.pt"
    frozen = load(experiment/'training_comparison.json')
    config = load(experiment/'config.json')
    if (config['plan']!=digest(root/'plan.json') or any(digest(Path(k))!=v for k,v in config['files'].items())
            or not plan['no_retries'] or plan['actor']!=digest(model) or plan['visual']!=digest(visual)
            or digest(weights)!=frozen['final'] or set(plan['train'])&set(plan['held']) or
            len(set(plan['held']))!=len(plan['held']) or plan['frozen_update']!=plan['updates']):
        raise ValueError('Different policy, inputs or experiment')
    return plan,model,visual,weights


def controller(plan):
    if plan['conditions']==['bc','rl'] and plan.get('period',PERIOD)==PERIOD:
        return Residual,load_motor,PERIOD
    if plan['conditions']==['bc','fast'] and plan['period']==FAST_PERIOD:
        return Fast,load_fast,FAST_PERIOD
    raise ValueError('Different controller layout')


def run(root,base,experiment,index):
    plan,model,visual,weights = policies(root,base,experiment)
    if index not in range(len(plan['held'])) or plan['horizon_queries']!=363:
        raise ValueError('Different development plan')
    seed = plan['held'][index]
    if not 0<=seed<10**9:
        raise ValueError('Reserved seed')
    servo_type,loader,period = controller(plan)
    folder = root/(plan['conditions'][1]+str(index))
    folder.mkdir(exist_ok=False)
    save(folder/'attempt.json',dict(seed=seed,plan=digest(root/'plan.json'),residual=digest(weights)))
    with BareEnv(seed) as env:
        cell = env._cell
        save(folder/'initial.json',dict(scope='heel-free-turn-ppo',tool=VERSION,domain=asdict(cell.domain),
              mujoco=mj.__version__,weights=dict(actor=digest(model),visual=digest(visual),residual=digest(weights))))
        limits = cell.model.actuator_ctrlrange
        actor = Actor(model,visual,limits,gpu=True)
        servo = servo_type(loader(weights,model,visual),limits)
        obs = env.observe()
        nominal,rows,decisions = [],[],[]
        try:
            while obs['rgb'] is None and not env.failure:
                nominal.append(obs['previous'].astype(float))
                obs = env.step(obs['previous'])
                servo.append(cell.controller.history[-1][0])
            for _ in range(plan['horizon_queries']):
                if env.failure:
                    break
                obs['previous'] = nominal[-1].astype('f')
                rows.append((crop(obs['rgb']),obs['sensors'],obs['previous'],env._tick))
                chunk = actor.act(obs)
                for block in np.split(chunk,100//period):
                    tick = env._tick
                    goals,x,a = servo.adjust(block,cell.prev)
                    decisions.append((tick,x,a))
                    nominal.extend(block)
                    obs = env.step(goals)
                    for h in cell.controller.history[tick:]:
                        servo.append(h[0])
                    if env.failure:
                        break
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            env.failure = str(exc)
        n = len(cell.trace['ctrl'])
        w = {k:np.asarray(v[:n]) for k,v in cell.trace.items()}
        w.update(nominal=np.asarray(nominal[:n]),end_qpos=cell.data.qpos,end_qvel=cell.data.qvel,
                 fields=np.asarray(cell.fields),spill=cell.powder.lost,final_surface=cell.powder.surface())
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f,**w)
        cell.controller.save(folder/'packets.npz')
        with (folder/'observations.npz').open('xb') as f:
            np.savez_compressed(f,**dict(zip(('rgb','sensors','previous','ticks'),zip(*rows),strict=True)))
        with (folder/'decisions.npz').open('xb') as f:
            np.savez_compressed(f,**dict(zip(('ticks','obs','latent'),zip(*decisions),strict=True)))
        result = evaluate(w,cell.domain,env.failure,cell.return_tick)
        result.update(seed=seed,queries=len(rows),decisions=len(decisions),picked=bool(cell.picked),dose=float(cell.dose),
                      max_lift_mm=float((w['qpos'][:,55]-cell.floor_z).max()*1000),
                      three_digit_ms=int((w['grip_n'].min(1)>.5).sum()))
        save(folder/'result.json',result)
        print(result,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','experiment'):
        p.add_argument(key,type=Path)
    p.add_argument('index',type=int)
    run(**vars(p.parse_args()))
