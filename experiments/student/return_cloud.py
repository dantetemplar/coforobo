"""Transfer, dose and loaded return. Only train demonstrations can be exported."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import ROOT, SOURCE, gpu, groups, mounts
from experiments.student.ppo_cloud import replay_setup
from experiments.student.split import representatives

app=modal.App('coforobo-return05')
OUT=Path('out/student05')
BASE='11ee2b1ea1766426e9d9ad307735036ef7bf7ec1ca6acc420fb90091db91913c'


@app.function(image=gpu,cpu=1,memory=4096,volumes=mounts,max_containers=16,timeout=140,retries=0)
def extend(name,receipt):
    import io

    import numpy as np
    import torch

    replay_setup()
    from experiments.student.drive_fit import load_item
    torch.set_num_threads(1)
    if name not in groups()['train']:
        raise ValueError('Training only')
    data=load_item(DEST,receipt)
    buf=io.BytesIO()
    np.savez_compressed(buf,desired=data['desired'][20009:28200:10].numpy(),
                        measured=data['sensors'][200:282,-266:-221].numpy(),source=receipt['sha256'])
    return name,buf.getvalue()


@app.function(image=gpu,cpu=1,memory=4096,volumes=mounts,max_containers=16,timeout=160,retries=0)
def complete(name,receipt):
    import io

    import numpy as np
    import torch

    replay_setup()
    from experiments.student.drive_fit import load_item
    torch.set_num_threads(1)
    if name not in groups()['train']:
        raise ValueError('Training only')
    data=load_item(DEST,receipt)
    buf=io.BytesIO()
    np.savez_compressed(buf,desired=data['desired'][9::10].numpy(),measured=data['sensors'][:,-266:-221].numpy(),
                        ticks=data['ticks'].numpy(),samples=len(data['desired']),source=receipt['sha256'])
    return name,buf.getvalue()


@app.function(image=gpu,gpu='L4',cpu=1,memory=6144,volumes=mounts,max_containers=2,timeout=900,retries=0)
def trial(name,sha,duration):
    import cv2
    import torch

    replay_setup()
    from experiments.student.grasp_eval import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder='field04' if sha==BASE else 'field05'
    model=ROOT/folder/(sha+'.npz')
    if hashlib.sha256(model.read_bytes()).hexdigest()!=sha:
        raise ValueError('Checkpoint mismatch')
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    row=evaluate(domain,model,limit=duration)
    return dict(**row,name=name,sha256=sha,seed=domain['seed'])


@app.local_entrypoint()
def main(action: str='extend'):
    parts=groups()
    folder=OUT/action
    folder.mkdir(exist_ok=True,parents=True)
    if action in ('extend','complete'):
        manifest=json.loads(Path('out/student03/manifest.json').read_text())
        jobs=[(n,manifest['train'][n]) for n in representatives(parts['train']) if not (folder/(n+'.npz')).exists()]
        for name,blob in (complete if action=='complete' else extend).starmap(jobs,order_outputs=False):
            with (folder/(name+'.npz')).open('xb') as f:
                f.write(blob)
            print(name,len(blob),flush=True)
        return
    if action!='probe':
        raise ValueError(action)
    jobs=[(n,BASE,12500) for n in representatives(parts['train']) if not (folder/(n+'.json')).exists()]
    for r in trial.starmap(jobs,order_outputs=False):
        with (folder/(r['name']+'.json')).open('x') as out:
            json.dump(r,out,indent=2,allow_nan=False)
        print(r['name'],r['samples'],r['failure'],flush=True)
