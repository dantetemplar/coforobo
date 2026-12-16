"""Training-only fixed tactile-gain sweep and command recording. Not an evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, SOURCE, gpu, groups, mounts
from experiments.student.ppo_cloud import replay_setup
from experiments.student.return_cloud import BASE
from experiments.student.split import representatives

app=modal.App('coforobo-tactile05')
OUT=Path('out/student05')


@app.function(image=gpu,gpu='L4',cpu=1,memory=5120,volumes=mounts,max_containers=2,timeout=900,retries=0)
def run(name,gain):
    import cv2
    import numpy as np
    import torch

    replay_setup()
    from experiments.student.grasp_eval import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if name not in groups()['train']:
        raise ValueError('Training scenes only')
    model=ROOT/'field04'/(BASE+'.npz')
    if hashlib.sha256(model.read_bytes()).hexdigest()!=BASE:
        raise ValueError('Model mismatch')
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    row=evaluate(domain,model,limit=20000,tactile=gain,record=True)
    cmd=row.pop('commands')
    obs=row.pop('observations')
    np.savez_compressed(Path('/tmp')/'x.npz',commands=cmd,observations=obs)
    return dict(**row,name=name,gain=gain,sha256=BASE),Path('/tmp/x.npz').read_bytes()


@app.local_entrypoint()
def main(action: str='sweep'):
    parts=groups()
    names=list(representatives(parts['train']))
    if action!='sweep':
        raise ValueError(action)
    folder=OUT/'sweep'
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(n,g) for g in (0.,.012,.024) for n in names if not (folder/f'{n}_{g}.json').exists()]
    for row,blob in run.starmap(jobs,order_outputs=False):
        key=f"{row['name']}_{row['gain']}"
        (folder/(key+'.npz')).write_bytes(blob)
        with (folder/(key+'.json')).open('x') as f:
            json.dump(row,f,indent=2,allow_nan=False)
        print(key,row['passed'],row['failure'],round(row['basket_g'],2),flush=True)
