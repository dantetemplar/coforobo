"""PPO on CPU; only validation BC rendering requests L4. Each action is a paid Modal job."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.probes.modal_apps.expert import setup
from experiments.student.cloud import ROOT, SOURCE, gpu, groups, kernels, run, station_image
from experiments.student.cloud import mounts as vision_mounts
from experiments.student.split import representatives

app = modal.App('coforobo-ppo02')
OUT = Path('out/expert/fit02')
CKPT = 'checkpoint_0040.pt'
mounts: dict = {'/student':run,'/warp-cache':kernels}


@app.function(image=station_image,gpu='L4',cpu=1, memory=4096, volumes=mounts, timeout=900, max_containers=2, retries=0)
def score(name: str, weights: bytes | None):
    import tempfile

    setup()
    from coforobo.scripts.eval_expert import evaluate
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path('/expert.pt')
        if weights:
            checkpoint = Path(tmp)/CKPT
            checkpoint.write_bytes(weights)
        row = evaluate(ROOT/'refs'/(name+'.npz'),checkpoint,baseline=weights is None)
        return dict(name=name,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),physical=row)


def replay_setup():
    # Match the recording's numeric libraries even on CPU-only machines.
    import os
    os.environ['MUJOCO_GL'] = os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    setup()


@app.function(image=gpu,gpu='L4',cpu=10, memory=24576, volumes=mounts, timeout=1000, retries=0)
def fit():
    import subprocess
    import sys
    import tempfile

    replay_setup()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/'fit'
        subprocess.run([sys.executable,'-m','experiments.student.ppo_fit',str(ROOT),str(target)],
                       check=True,timeout=940)
        return {p.name:p.read_bytes() for p in target.iterdir()}


@app.function(image=gpu, gpu='L4', cpu=3, memory=14336, volumes=vision_mounts,
              max_containers=5, timeout=180, retries=0)
def capture(name: str):
    import tempfile

    import numpy as np
    import torch

    from experiments.probes.modal_apps.bare_student import setup as visual_setup
    visual_setup()
    from experiments.student.physical import rollout
    from experiments.student.vision import models
    if name not in groups()['val']:
        raise ValueError(name)
    models()
    path = ROOT/'ppo02_val'/(name+'.npz')
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp)/'bc.pt'
            domain = json.loads((SOURCE/name/'result.json').read_text())['domain']
            row = rollout(domain,ROOT/'bc.pt',record,limit=2200)
            if row['decisions'] < 22:
                raise ValueError(row)
            r = torch.load(record,map_location='cpu',weights_only=True)
            with path.open('xb') as f:
                np.savez(f,ticks=r['ticks'],q=r['q'].numpy(),dq=r['dq'].numpy(),
                         commands=r['commands'].numpy(),ctrl=r['ctrl'].numpy())
            run.commit()
    return dict(name=name,prefix=hashlib.sha256(path.read_bytes()).hexdigest())


@app.function(image=gpu,gpu='L4',cpu=1, memory=5120, volumes=mounts, timeout=900, max_containers=2, retries=0)
def recover(name: str, index: int, mode: str, weights: bytes | None):
    import tempfile

    import numpy as np
    import torch

    replay_setup()
    from coforobo.expert.env import EnvConfig
    from coforobo.expert.policy import ExpertPolicy
    from coforobo.expert.worker import WindowEnv
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path('/expert.pt')
        if weights:
            checkpoint = Path(tmp)/CKPT
            checkpoint.write_bytes(weights)
        policy = ExpertPolicy(checkpoint)
        env = WindowEnv(ROOT/'refs'/(name+'.npz'),EnvConfig(**policy.meta['env']))
        path = ROOT/'ppo02_val'/(name+'.npz')
        info = env.window(phase='student',prefix=str(path),index=index,horizon_steps=env.reference.length)
        while not env.done:
            env.step(np.zeros(29) if mode=='zero' else policy.act(*env.observe()))
        audit = env.report or {}
        return dict(name=name,index=index,mode=mode,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    prefix=hashlib.sha256(path.read_bytes()).hexdigest(),start=info,stop=env.tick,
                    success=bool(audit.get('physical') and env.tick==env.reference.length),
                    failure=env.failure or audit.get('failure'),audit=audit)


@app.function(image=gpu,gpu='L4',cpu=1, memory=5120, volumes=mounts, timeout=900, max_containers=2, retries=0)
def probe(name: str, weights: bytes):
    """Measure tracking error before the expert has executed its first command."""
    import tempfile

    import numpy as np
    import torch

    replay_setup()
    from coforobo.expert.env import EnvConfig
    from coforobo.expert.policy import ExpertPolicy
    from coforobo.expert.reference import CTRL
    from coforobo.expert.worker import WindowEnv
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)/CKPT
        checkpoint.write_bytes(weights)
        policies = [ExpertPolicy('/expert.pt'),ExpertPolicy(checkpoint)]
    env = WindowEnv(ROOT/'refs'/(name+'.npz'),EnvConfig(**policies[1].meta['env']))
    path = ROOT/'ppo02_val'/(name+'.npz')
    rows = []
    for index in (15,21):
        env.window(phase='student',prefix=str(path),index=index,horizon_steps=1)
        x = env.data.qpos[env.ctrl_pos]-env.reference.qpos[env.tick,env.ctrl_pos]
        j = int(np.argmax(abs(x)))
        offsets = [env.scale[CTRL]*p.act(*env.observe()) for p in policies]
        rows.append(dict(index=index,tick=env.tick,max_rad=float(abs(x[j])),
                         joint=env.model.actuator(int(CTRL[j])).name,
                         old_new_delta_rad=float(abs(offsets[0]-offsets[1]).max())))
    return dict(name=name,prefix=hashlib.sha256(path.read_bytes()).hexdigest(),errors=rows)


def recovery_job(action, names):
    dest = OUT/action
    dest.mkdir(exist_ok=True,parents=True)
    if action in ('capture','probe'):
        missing = [n for n in names if not (dest/(n+'.json')).exists()]
        if action=='capture':
            rows = capture.map(missing,order_outputs=False)
        else:
            weights = (OUT/CKPT).read_bytes()
            rows = probe.starmap([(n,weights) for n in missing],order_outputs=False)
    else:
        weights = (OUT/CKPT).read_bytes() if action=='new' else None
        cases = [(n,i,action,weights) for n in names for i in (15,21) if not (dest/f'{n}_{i}.json').exists()]
        rows = recover.starmap(cases,order_outputs=False)
    for row in rows:
        suffix = '' if action in ('capture','probe') else '_'+str(row['index'])
        with (dest/(row['name']+suffix+'.json')).open('x') as out:
            json.dump(row,out,indent=2,allow_nan=False)
        print(row['name'],suffix,row.get('success'),row.get('failure'),flush=True)


@app.local_entrypoint()
def main(action: str='base'):
    parts = groups()
    if action in ('capture','probe','old','new','zero'):
        return recovery_job(action,list(representatives(parts['val'])))
    if action == 'fit':
        OUT.mkdir(exist_ok=True,parents=True)
        if (OUT/CKPT).exists():
            raise FileExistsError(CKPT)
        files = fit.remote()
        for name in sorted(files,key=lambda k:k==CKPT):
            with (OUT/name).open('xb') as f:
                f.write(files[name])
        return
    if action not in ('base','val','test'):
        raise ValueError(action)
    if action == 'test' and not all((OUT/'val'/(n+'.json')).exists() for n in parts['val']):
        raise ValueError('Complete the validation audits first')
    if action == 'base':
        names = sorted(parts['val'] | parts['test'])
        weights = None
    else:
        names = sorted(parts[action])
        weights = (OUT/CKPT).read_bytes()
    dest = OUT/action
    dest.mkdir(exist_ok=True,parents=True)
    cases = [(n,weights) for n in names if not (dest/(n+'.json')).exists()]
    for row in score.starmap(cases,order_outputs=False):
        with (dest/(row['name']+'.json')).open('x') as out:
            json.dump(row,out,indent=2,allow_nan=False)
        print(row['name'],row['physical']['completed'],row['physical']['failure'],flush=True)
