"""One native H2 transfer attempt on the heel-free station. No teacher or retries."""
import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.bare import BareEnv,VERSION
from experiments.common.cell_teacher import save
from experiments.grip.loaded_servo import install
from experiments.stable.stable_actor import Actor
from experiments.stable.stable_sight import crop


def run(root,folder,seed,gpu,prefix_model=None,visual=None,turn=False,camera=None):
    if not 0<=seed<10**9:
        raise ValueError('Development scenes only')
    weights = dict(actor=root/'field9/actor.pt',visual=root/'visual1/visual.npz',
                   wrist=root/'wrist7/wrist.pt',hand=root/'bothplus1/hand.pt')
    if bool(prefix_model)!=bool(visual) or (turn and not prefix_model):
        raise ValueError('Specify both prefix weights and visual model')
    if prefix_model:
        weights = dict(actor=prefix_model,visual=visual)
    environment,policy,window,extra = BareEnv,Actor,crop,{}
    if camera:
        from experiments.perception.fisheye_sight import FisheyeActor,FisheyeEnv,VERSION as LENS,crop as window
        if camera!=LENS or not prefix_model:
            raise ValueError('Unknown camera')
        environment,policy,extra = FisheyeEnv,FisheyeActor,dict(camera=camera)
    folder.mkdir(exist_ok=False,parents=True)
    with environment(seed) as env:
        cell = env._cell
        scope = 'heel-free-turn' if turn else 'heel-free-prefix' if prefix_model else 'heel-free-transfer'
        save(folder/'initial.json',dict(scope=scope,tool=VERSION,domain=asdict(cell.domain),
                                        mujoco=mj.__version__,weights={k:digest(v) for k,v in weights.items()},
                                        **extra))
        actor = policy(weights['actor'],weights['visual'],cell.model.actuator_ctrlrange,gpu=gpu)
        if prefix_model and actor.axes!=(29 if turn else 21):
            raise ValueError('Expected a pickup/grind prefix controller')
        nominal = None if prefix_model else install(cell,weights['wrist'],hand=weights['hand'])
        obs = env.observe()
        rows = []
        try:
            while obs['rgb'] is None and not env.failure:
                obs = env.step(obs['previous'])
            for _ in range(363 if turn else 282 if prefix_model else 600):
                if env.failure:
                    break
                rows.append((window(obs['rgb']),obs['sensors'],obs['previous'],env._tick))
                obs = env.step(actor.act(obs))
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            env.failure = str(exc)
        n = len(cell.trace['ctrl'])
        w = {k:np.asarray(v[:n]) for k,v in cell.trace.items()}
        if nominal is None:
            nominal = [h[6] for h in cell.controller.history]
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f,**w,nominal=nominal[:n],end_qpos=cell.data.qpos,end_qvel=cell.data.qvel,
                                fields=cell.fields,spill=cell.powder.lost,final_surface=cell.powder.surface())
        cell.controller.save(folder/'packets.npz')
        with (folder/'observations.npz').open('xb') as f:
            np.savez_compressed(f,**dict(zip(('rgb','sensors','previous','ticks'),zip(*rows),strict=True)))
        if prefix_model:
            if turn:
                from experiments.bare.bare_turn import evaluate
            else:
                from experiments.bare.bare_prefix import evaluate
            w.update(nominal=np.asarray(nominal[:n]),end_qpos=cell.data.qpos,
                     fields=np.asarray(cell.fields),spill=cell.powder.lost)
            report = evaluate(w,cell.domain,env.failure,cell.return_tick)
        else:
            report = env.evaluate()
        report.update(seed=seed,queries=len(rows),picked=bool(cell.picked),dose=float(cell.dose),
                      max_lift_mm=float((w['qpos'][:,55]-cell.floor_z).max()*1000),
                      three_digit_ms=int((w['grip_n'].min(1)>.5).sum()))
        save(folder/'result.json',report)
        print(report,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('seed',type=int)
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--prefix-model',type=Path)
    p.add_argument('--turn',action='store_true')
    p.add_argument('--visual',type=Path)
    p.add_argument('--camera',choices=('h2-fisheye-1',))
    run(**vars(p.parse_args()))
