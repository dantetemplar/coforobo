"""CPU experiment: BC from raw rectified imagery on the immutable scene split."""
from __future__ import annotations

import json
from pathlib import Path

import modal

from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import ROOT, SOURCE, gpu, groups, mounts
from experiments.student.ppo_cloud import replay_setup
from experiments.student.split import representatives

app=modal.App('coforobo-grasp04')
OUT=Path('out/student04')


@app.function(image=gpu,gpu='L4',cpu=1,memory=8192,volumes=mounts,max_containers=2,timeout=600,retries=0)
def extract(name,receipt):
    import io

    import cv2
    import numpy as np
    import torch

    replay_setup()
    from coforobo.env.bare import BareStation
    from coforobo.perception.stereo_rgbd import Eyes
    from coforobo.policy.pickup_bc import park
    from experiments.student.drive_fit import load_item
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if name not in groups()['train'] and name not in groups()['val']:
        raise ValueError('Never export held-out test actions')
    data=load_item(DEST,receipt)
    cfg=BareStation.from_record(json.loads((SOURCE/name/'result.json').read_text())['domain'])
    m,bed=cfg.build(fixed=True)
    q=park(m)
    q[m.joint('head_pitch_joint').qposadr.item()]=.82
    eyes=Eyes(m)
    try:
        pair=eyes.pair(q,bed.surface(),0.,0,cfg.noise,np.random.default_rng([cfg.seed,4242,0]))
        images=[cv2.imencode('.png',cv2.cvtColor(x[:,eyes.g.margin:],cv2.COLOR_RGB2GRAY))[1] for x in pair]
    finally:
        eyes.close()
    buf=io.BytesIO()
    np.savez_compressed(buf,left=images[0],right=images[1],desired=data['desired'][9:8000:10].numpy(),
                        trim=data['trim'][9:8000:10].numpy(),measured=data['sensors'][:80,-266:-221].numpy(),
                        source=receipt['sha256'])
    return name,buf.getvalue()


@app.function(image=gpu,cpu=1,memory=3584,volumes=mounts,max_containers=16,timeout=140,retries=0)
def extended(name,receipt):
    import io

    import numpy as np
    import torch

    replay_setup()
    from experiments.student.drive_fit import load_item
    torch.set_num_threads(1)
    if name not in groups()['train']:
        raise ValueError('Motor labels from training only')
    data=load_item(DEST,receipt)
    buf=io.BytesIO()
    np.savez_compressed(buf,desired=data['desired'][9:20000:10].numpy(),
                        measured=data['sensors'][:200,-266:-221].numpy(),source=receipt['sha256'])
    return name,buf.getvalue()


@app.function(image=gpu,gpu='L4',cpu=1,memory=4608,volumes=mounts,max_containers=2,timeout=900,retries=0)
def trial(name,weights,blind,limit):
    import hashlib
    import tempfile

    import cv2
    import torch

    replay_setup()
    from experiments.student.grasp_eval import evaluate
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if name.startswith('fresh_'):
        from dataclasses import asdict

        from coforobo.env.bare import BareStation
        domain=asdict(BareStation.draw(int(name.split('_')[1])))
        if domain['coffee']!='hybrid-2' or 1427000000<=domain['seed']<1427000400:
            raise ValueError('Fresh groups require hybrid-2')
    else:
        domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    if isinstance(weights,str):
        sha=weights
        weights=(ROOT/'field04'/(sha+'.npz')).read_bytes()
        if hashlib.sha256(weights).hexdigest()!=sha:
            raise ValueError('Weight mismatch')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'actor.npz'
        path.write_bytes(weights)
        row=evaluate(domain,path,blind,limit)
    row.update(name=name,seed=domain['seed'],coffee=domain.get('coffee','columns'),blind=blind,sha256=hashlib.sha256(weights).hexdigest())
    return row


@app.local_entrypoint()
def main(action: str='extract',model: str='field01'):
    parts=groups()
    if action in ('extract','extend'):
        folder=OUT/('long' if action=='extend' else 'data')
        folder.mkdir(exist_ok=True,parents=True)
        manifest=json.loads(Path('out/student03/manifest.json').read_text())
        use=('train',) if action=='extend' else ('train','val')
        func=extended if action=='extend' else extract
        todo=[(n,manifest[k][n]) for k in use for n in representatives(parts[k])
              if not (folder/(n+'.npz')).exists()]
        for name,blob in func.starmap(todo,order_outputs=False):
            with (folder/(name+'.npz')).open('xb') as f:
                f.write(blob)
            print(name,len(blob),flush=True)
        return
    if action in ('val','test','train','freshA','freshB','dose','dose_test','dose_new'):
        import hashlib

        from experiments.student.grasp_report import select, series
        if action in ('dose_test','dose_new'):
            model=select()
        plan=json.loads(Path('experiments/student/grasp04.json').read_text())
        blob=(OUT/(model+'.npz')).read_bytes()
        if action in ('test','freshA','freshB') and hashlib.sha256(blob).hexdigest()!=plan['sha256']:
            raise ValueError('Expected frozen field01')
        names=list(representatives(parts['train'])) if action=='train' else list(series(action))
        limit=20000 if action.startswith('dose') else 6250
        payload=hashlib.sha256(blob).hexdigest() if limit==20000 else blob
        dest=OUT/model/action
        dest.mkdir(exist_ok=True,parents=True)
        cases=[(n,payload,b,limit) for n in names for b in ((False,) if action.startswith('dose') else (False,True))
               if not (dest/(n+('_blind' if b else '')+'.json')).exists()]
        for row in trial.starmap(cases,order_outputs=False):
            key=row['name']+('_blind' if row['blind'] else '')
            with (dest/(key+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(key,row['passed'],round(row['max_mm'],1),row['samples'],row['failure'],flush=True)
        return
    raise ValueError(action)
