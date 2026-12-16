"""Bounded GPU batches. No model volume, episode bank or teacher checkpoint."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import modal

from experiments.probes.modal_apps.warp_runtime import kernels, runtime

app = modal.App('coforobo-solo-ppo')
ROOT = Path('out/expert/solo04')
image = (runtime
         .add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
         .add_local_dir('experiments','/app/experiments',ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment','/app/data/equipment')
         .add_local_file('out/pickup.xml','/app/out/pickup.xml')
         .add_local_file('out/wbc_pickup_h2.xml','/app/out/wbc_pickup_h2.xml'))


@app.function(image=image,gpu='L4',cpu=1,memory=8192,max_containers=2,timeout=900,retries=0,
              volumes={'/warp-cache':kernels})
def trial(seed, sample, blind, model):
    import os
    import tempfile

    os.environ['MUJOCO_GL'] = os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    import cv2
    import numpy as np
    import torch

    from experiments.probes.modal_apps.expert import setup
    from experiments.student.solo_run import episode
    setup()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'actor.npz'
        path.write_bytes(model)
        row,batch = episode(path,seed,sample=sample,blind=blind)
    out = io.BytesIO()
    if sample:
        np.savez(out,**batch)
    return row,out.getvalue()


@app.local_entrypoint()
def main(batch: str, actor: str='bc', count: int=8, start: int=880010000,
         sample: bool=False, blind: bool=False):
    if not 1<=count<=16 or not 0<=start<start+count<=10**9 or (sample and blind):
        raise ValueError('Bounded train/development batch only')
    model = (ROOT/(actor+'.npz')).read_bytes()
    digest = hashlib.sha256(model).hexdigest()
    dest = ROOT/batch
    dest.mkdir(exist_ok=False)
    seeds = list(range(start,start+count))
    plan = dict(sha256=digest,sample=sample,blind=blind,seeds=seeds)
    (dest/'plan.json').write_text(json.dumps(plan))
    for row,blob in trial.map(seeds,kwargs=dict(sample=sample,blind=blind,model=model),order_outputs=False):
        if row['sha256']!=digest or row['seed'] not in seeds:
            raise ValueError('Unexpected trial')
        name = str(row['seed'])
        if sample:
            row['data_sha256'] = hashlib.sha256(blob).hexdigest()
            (dest/(name+'.npz')).write_bytes(blob)
        with (dest/(name+'.json')).open('x') as out:
            json.dump(row,out,indent=2,allow_nan=False)
        print(name,row['steps'],row['passed'],row['audit']['failure'],flush=True)
