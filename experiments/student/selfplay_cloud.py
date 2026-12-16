"""Success-filtered self-imitation on a disjoint training seed range."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, gpu, mounts
from experiments.student.ppo_cloud import replay_setup
from experiments.student.return_cloud import BASE

app=modal.App('coforobo-selfplay05')
OUT=Path('out/student05')
PLAN_PATH=Path('experiments/student/selfplay05.json') if modal.is_local() else Path('/app/experiments/student/selfplay05.json')
PLAN=json.loads(PLAN_PATH.read_text())


@app.function(image=gpu,gpu='L4',cpu=1,memory=5120,volumes=mounts,max_containers=2,timeout=900,retries=0)
def play(seed,sha):
    from dataclasses import asdict

    import cv2
    import numpy as np
    import torch

    replay_setup()
    from coforobo.env.bare import BareStation
    from experiments.student.grasp_eval import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if not PLAN['train_start']<=seed<PLAN['train_start']+PLAN['train_count']:
        raise ValueError('Self-play seeds must stay in the training range')
    folder='field04' if sha==BASE else 'field05'
    model=ROOT/folder/(sha+'.npz')
    if hashlib.sha256(model.read_bytes()).hexdigest()!=sha:
        raise ValueError('Checkpoint mismatch')
    domain=asdict(BareStation.draw(seed))
    row=evaluate(domain,model,limit=20000,record=True)
    blob=io.BytesIO()
    if row['passed']:
        np.savez_compressed(blob,**{k:row[k] for k in ('commands','observations','left','right','lag')})
    for k in ('commands','observations','left','right','lag'):
        row.pop(k)
    return dict(**row,seed=seed,coffee=domain['coffee'],sha256=sha),blob.getvalue()


@app.function(image=gpu,gpu='L4',cpu=1,memory=5120,volumes=mounts,max_containers=2,timeout=900,retries=0)
def heldout(name,sha,blind,limit=20000):
    from experiments.student.grasp_cloud import trial
    return trial.local(name,sha,blind,limit)


@app.local_entrypoint()
def main(action: str='play',model: str=BASE,limit: int=20000):
    if action=='play':
        folder=OUT/'play'
        folder.mkdir(exist_ok=True,parents=True)
        seeds=range(PLAN['train_start'],PLAN['train_start']+PLAN['train_count'])
        jobs=[(s,model) for s in seeds if not (folder/f'{s}.json').exists()]
        for row,blob in play.starmap(jobs,order_outputs=False):
            if blob:
                (folder/f"{row['seed']}.npz").write_bytes(blob)
            with (folder/f"{row['seed']}.json").open('x') as f:
                json.dump(row,f,indent=2,allow_nan=False)
            print(row['seed'],row['passed'],row['failure'],flush=True)
        return
    from experiments.student.cloud import groups
    from experiments.student.split import representatives
    if action=='val':
        names=list(representatives(groups()['val']))
    elif action=='val2':
        start,count=PLAN['validation2']
        if start<PLAN['train_start']+PLAN['train_count']:
            raise ValueError('Validation overlaps self-play fit')
        names=[f'fresh_{s}' for s in range(start,start+count)]
    elif action=='cycle_final':
        names=[f'fresh_{s}' for s in PLAN['cycle_final']]
        plan=json.loads(Path('out/student05/cycle_choice.json').read_text())
        if plan['sha256']!=model:
            raise ValueError('Final cycle model must be the frozen choice')
    elif action=='final':
        names=[f'fresh_{s}' for s in PLAN['final']]
    else:
        raise ValueError(action)
    folder=OUT/model[:12]/(action+('' if limit==20000 else f'_{limit}'))
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(n,model,False,limit) for n in names if not (folder/(n+'.json')).exists()]
    for row in heldout.starmap(jobs,order_outputs=False):
        with (folder/(row['name']+'.json')).open('x') as f:
            json.dump(row,f,indent=2,allow_nan=False)
        print(row['name'],row['passed'],row['failure'],flush=True)
