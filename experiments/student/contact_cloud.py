"""Bounded contact PPO experiments, separate from the archived fit02 runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, gpu, groups, run
from experiments.student.ppo_cloud import mounts, replay_setup
from experiments.student.split import representatives

app = modal.App('coforobo-contact03')
OUT = Path('out/expert/fit03')
CACHE = ROOT/'contact03'


@app.function(image=gpu,gpu='L4',cpu=1,memory=6144,volumes=mounts,max_containers=2,timeout=900,retries=0)
def prepare(name: str):
    import numpy as np
    import torch

    replay_setup()
    from coforobo.expert.contact_state import restore, snapshot
    from coforobo.expert.env import EnvConfig, ExpertEnv
    from coforobo.expert.policy import ExpertPolicy
    if name not in groups()['train']:
        raise ValueError('Training snapshots only')
    torch.set_num_threads(1)
    path = CACHE/(name+'.npz')
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.with_suffix('.json').exists():
        return json.loads(path.with_suffix('.json').read_text())
    policy = ExpertPolicy('/expert.pt')
    env = ExpertEnv(ROOT/'refs'/(name+'.npz'),EnvConfig(**policy.meta['env']))
    env.reset()
    r = env.reference
    turn = int(np.flatnonzero(r.qpos[:,-5]-r.qpos[0,-5]>.09)[0])
    start = turn//100*100-1200
    while env.tick<start and not env.done:
        env.step(policy.act(*env.observe()))
    if env.done:
        raise ValueError(env.failure)
    state = snapshot(env)
    a = policy.act(*env.observe())
    env.step(a)
    target = env.data.qpos.copy(),env.data.qvel.copy()
    tmp = Path('/tmp')/path.name
    np.savez(tmp,**state)
    restore(env,tmp,96)
    np.testing.assert_array_equal(a,policy.act(*env.observe()))
    env.step(a)
    np.testing.assert_array_equal(target[0],env.data.qpos)
    np.testing.assert_array_equal(target[1],env.data.qvel)
    while not env.done:
        env.step(policy.act(*env.observe()))
    loads = np.asarray(env.cell.trace['base_n'][100:])
    k = turn-start+100
    row = dict(name=name,tick=start,carry=turn,preload=state['preload'],load=state['base_n'],
               floor=float(loads[k-499:k+1].min()),failure=env.failure,sha256=hashlib.sha256(tmp.read_bytes()).hexdigest())
    path.write_bytes(tmp.read_bytes())
    path.with_suffix('.json').write_text(json.dumps(row))
    run.commit()
    return row


def prefix(name, target):
    import numpy as np
    import torch
    record = torch.load(ROOT/'rollins'/(name+'.pt'),weights_only=True,map_location='cpu')
    np.savez(target,ticks=record['ticks'],q=record['q'].numpy(),dq=record['dq'].numpy(),
             commands=record['commands'].numpy(),ctrl=record['ctrl'].numpy())


@app.function(image=gpu,gpu='L4',cpu=1,memory=4608,volumes=mounts,max_containers=2,timeout=900,retries=0)
def inspect_train(name: str, loaded: bool):
    import numpy as np
    import torch

    replay_setup()
    from coforobo.expert.contact import ContactEnv
    from coforobo.expert.env import EnvConfig
    torch.set_num_threads(1)
    if name not in groups()['train']:
        raise ValueError(name)
    env=ContactEnv(ROOT/'refs'/(name+'.npz'),EnvConfig(action_scale=.0005),prior='/expert.pt',boost=0.)
    cases=[]
    path = Path('/tmp')/(name+'.npz')
    if not loaded:
        prefix(name,path)
    for key in ([0.,1.,2.,3.] if loaded else [15,21,-1]):
        if loaded:
            env.boost=float(key)
            env.window(phase='loaded',path=CACHE/path.name,horizon_steps=92)
        else:
            env.window(phase='student',prefix=str(path),index=int(key),horizon_steps=50)
        start=env.tick
        err=env.data.qpos[env.ctrl_pos]-env.reference.qpos[start,env.ctrl_pos]
        j=int(np.argmax(abs(err)))
        v0=float(env.data.qvel[env.ctrl_vel[j]])
        peak=0.
        while not env.done:
            env.step(np.zeros(7))
            peak=max(peak,float(abs(env.data.qpos[env.ctrl_pos]-env.reference.qpos[env.tick,env.ctrl_pos]).max()))
        cases.append(dict(key=key,start=start,steps=env.tick-start,err=float(err[j]),v0=v0,peak=peak,
                          joint=env.model.actuator(int(env.cell.pos.tolist().index(env.ctrl_pos[j]))).name,
                          floor=env.min_support if np.isfinite(env.min_support) else None,failure=env.failure))
    return dict(name=name,cases=cases)


@app.function(image=gpu,gpu='L4',cpu=10,memory=28672,volumes=mounts,max_containers=2,timeout=950,retries=0)
def train_seed(seed: int):
    import subprocess
    import sys
    import tempfile

    replay_setup()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'fit'
        subprocess.run([sys.executable,'-m','experiments.student.contact_fit',str(ROOT),str(out),str(seed)],
                       check=True,timeout=890)
        return seed,{p.name:p.read_bytes() for p in out.iterdir()}


@app.function(image=gpu,gpu='L4',cpu=1,memory=5376,volumes=mounts,max_containers=2,timeout=900,retries=0)
def evaluate(name: str, mode: str, index: int, weights: bytes | None):
    import tempfile

    import numpy as np
    import torch

    replay_setup()
    from coforobo.expert.contact import ContactEnv, ContactPolicy
    from coforobo.expert.env import EnvConfig
    from experiments.student.contact_fit import BOOST
    torch.set_num_threads(1)
    net = None
    if weights:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'policy.pt'
            path.write_bytes(weights)
            net = ContactPolicy(path)
    prior = None if mode=='plain' else '/expert.pt'
    env=ContactEnv(ROOT/'refs'/(name+'.npz'),EnvConfig(action_scale=.0005),prior=prior,boost=0. if mode=='legacy' else BOOST)
    if net:
        net.check(env)
    start = None
    prefix_hash = None
    if index:
        if name not in groups()['val']:
            raise ValueError(name)
        path = ROOT/'ppo02_val'/(name+'.npz')
        start = env.window(phase='student',prefix=str(path),index=index,horizon_steps=env.reference.length)
        if mode=='legacy':
            env.fork=-10000
        prefix_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        env.reset()
    fixed = np.zeros(7)
    if mode=='constant':
        # Post-hoc diagnostic: mean of the selected policy's force action on
        # validation only (±450 ms); no feedback to this channel at test time.
        fixed[6]=.030247884056260912
    actions = []
    while not env.done:
        u = net.act(*env.observe()) if net else fixed
        if abs(env.tick-env.turn)<450:
            actions.append(float(u[6]))
        env.step(u)
    audit=env.report or {}
    return dict(name=name+(f'_{index}' if index else ''),episode=name,mode=mode,index=index,
                prior=env.prior_sha256,sha256=hashlib.sha256(weights).hexdigest() if weights else None,
                start=start,prefix=prefix_hash,stop=env.tick,audit=audit,
                floor=env.min_support if np.isfinite(env.min_support) else None,
                force_u=float(np.mean(actions)) if actions else None,
                success=bool(audit.get('physical') and env.tick==env.reference.length),
                failure=env.failure or audit.get('failure'))


def save(folder,row):
    dest=OUT/folder
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/(row['name']+'.json')).open('x') as out:
        json.dump(row,out,indent=2,allow_nan=False)
    print(row['name'],row.get('floor'),row.get('failure'),flush=True)


@app.local_entrypoint()
def main(action: str='pilot',mode: str='anchor',part: str='val'):
    parts = groups()
    seeds=(31,47,83)
    ckpt='checkpoint_0040.pt'
    if action=='fit':
        if not all((OUT/'starts'/(n+'.json')).exists() for n in parts['train']):
            raise ValueError('Finish the training snapshots first')
        todo=[s for s in seeds if not (OUT/str(s)/ckpt).exists()]
        for seed,files in train_seed.map(todo,order_outputs=False):
            dest=OUT/str(seed)
            dest.mkdir(exist_ok=True,parents=True)
            for k in sorted(files,key=lambda k:k==ckpt):
                with (dest/k).open('xb') as f:
                    f.write(files[k])
            print('Trained',seed,flush=True)
        return
    if action.startswith('eval'):
        if mode=='selected':
            from experiments.student.contact_report import select
            mode=select(OUT,parts['val'])
        if mode not in ('legacy','plain','anchor','constant',*map(str,seeds)) or part not in ('val','test','recovery','sample'):
            raise ValueError((mode,part))
        weights=(OUT/mode/ckpt).read_bytes() if mode.isdigit() else None
        if part=='recovery':
            cases=[(n,i) for n in representatives(parts['val']) for i in (15,21)]
        elif part=='sample':
            cases=[(n,0) for n in representatives(parts['train']) if n.startswith(('ep0000','ep0025','ep0030'))]
        else:
            cases=[(n,0) for n in parts[part]]
        folder=part+'/'+mode
        todo=[(n,mode,i,weights) for n,i in cases if not (OUT/folder/(n+(f'_{i}' if i else '')+'.json')).exists()]
        for row in evaluate.starmap(todo,order_outputs=False):
            save(folder,row)
        return
    if action in ('loads','forks','smooth'):
        names = sorted(f.stem for f in Path('out/student01/collect').glob('*.json'))
        if action=='loads':
            names=[next(n for n in parts['train'] if n.startswith('ep'+k+'_')) for k in ('0000','0025')]
        for row in inspect_train.starmap([(n,action=='loads') for n in names],order_outputs=False):
            save(action,row)
        return
    if action in ('pilot','prepare'):
        names = sorted(parts['train'])
        if action=='pilot':
            names=[names[0],next(n for n in names if n.startswith('ep0025_'))]
        for row in prepare.map([n for n in names if not (OUT/'starts'/(n+'.json')).exists()],order_outputs=False):
            save('starts',row)
        return
    raise ValueError(action)
