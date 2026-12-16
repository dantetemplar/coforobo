"""Transformer-only experiment. No expert checkpoint in the image."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.probes.modal_apps.bare_student import base_image
from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import SOURCE, groups, mounts, run
from experiments.student.drive_cloud import MANIFEST, OUT
from experiments.student.split import representatives

app = modal.App('coforobo-scene-transformer')
RESULT = Path('out/student07')
image = (base_image.pip_install('transformers==5.27.1','defm==1.1.0').pip_install('pyarrow==19.0.1')
         .add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
         .add_local_dir('experiments','/app/experiments',ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment','/app/data/equipment')
         .add_local_file('out/pickup.xml','/app/out/pickup.xml'))


def matched():
    manifest = json.loads(MANIFEST.read_text())
    selected = {'train':{},'val':{}}
    for key in selected:
        for name in representatives(groups()[key]):
            info = json.loads((OUT/'latency'/(name+'.json')).read_text())
            if info['name']!=name or info['accepted']!=info['audit']['physical']:
                raise ValueError('Bad simulation receipt')
            if info['accepted']:
                selected[key][name] = dict(manifest[key][name],latency=info)
    if [len(selected[k]) for k in ('train','val')]!=[38,9]:
        raise ValueError('Incomplete matched set')
    return selected


@app.function(image=image,gpu=['L4','A10G','A100'],cpu=4,memory=19456,volumes=mounts,timeout=600,retries=0)
def train(data,mode):
    import tempfile

    from experiments.student.scene_fit import fit
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'model.pt'
        report = fit(DEST,data,path,mode=mode)
        blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    folder = DEST/'scene07'
    folder.mkdir(exist_ok=True)
    (folder/(sha+'.pt')).write_bytes(blob)
    run.commit()
    return dict(**report,sha256=sha),blob


@app.function(image=image,gpu=['A10G','L4','A100'],cpu=2,memory=10240,volumes=mounts,timeout=360,max_containers=4,retries=0)
def check(name,sha,limit,receipt):
    import tempfile

    import torch

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from experiments.student.physical import rollout
    if name not in representatives(groups()['val']):
        raise ValueError('Only validation')
    path = DEST/'scene07'/(sha+'.pt')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Wrong Transformer weights')
    domain = json.loads((SOURCE/name/'result.json').read_text())['domain']
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp)/'trace.pt'
        row = rollout(domain,path,trace,limit=limit,scene=True)
        # Only after the autonomous run has ended. Compare the robot's actual
        # previous actions to the delayed, physically verified replay.
        from experiments.student.drive_fit import load_item
        logs = torch.load(trace,weights_only=True,map_location='cpu')
        baseline = load_item(DEST,receipt)
        n = min(len(logs['sensors']),len(baseline['sensors']))
        diff = logs['sensors'][:n,-45:]-baseline['sensors'][:n,-45:]
        drift = {i:float(diff[i,17:24].abs().max()*1000) for i in [0,1,3,5,10,20,40,60,80] if i<n}
    return dict(**row,name=name,sha256=sha,limit=limit,left_drift_mrad=drift)


@app.function(image=image,cpu=3,memory=8192,volumes=mounts,timeout=240,retries=0)
def paired(data,checkpoints):
    import torch

    from coforobo.policy.scene_student import load_scene
    from experiments.student.drive_fit import group_data
    from experiments.student.scene_fit import metrics
    torch.set_num_threads(2)
    val = group_data(DEST,data,'cpu')
    result = {}
    for key,sha in checkpoints.items():
        path = DEST/'scene07'/(sha+'.pt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError('Wrong ablation weights')
        model = load_scene(path,'cpu')
        result[key] = dict(sha256=sha,**metrics(model,val,separate=True))
    return result


@app.local_entrypoint()
def main(action: str='train', count: int=3, limit: int=8500, flat: bool=False, mode: str='stereopatch'):
    if mode not in ('stereopatch','flat','first','direct') or (flat and mode!='stereopatch'):
        raise ValueError('Invalid mode')
    mode = 'flat' if flat else mode
    result = RESULT if mode=='stereopatch' else RESULT/mode
    result.mkdir(exist_ok=True,parents=True)
    if action=='train':
        manifest = matched()
        dest = result/'bc.pt'
        if dest.exists():
            raise FileExistsError(dest)
        report,blob = train.remote(manifest,mode)
        if hashlib.sha256(blob).hexdigest()!=report['sha256']:
            raise ValueError('Bad download')
        dest.write_bytes(blob)
        report['names'] = {k:list(rows) for k,rows in manifest.items()}
        with dest.with_suffix('.json').open('x') as out:
            json.dump(report,out,indent=2,allow_nan=False)
        print(report['validation'],flush=True)
    elif action=='compare':
        variant = 'flat' if mode=='stereopatch' else mode
        files = {'stereopatch':RESULT/'bc.json',variant:RESULT/variant/'bc.json'}
        checkpoints = {k:json.loads(p.read_text())['sha256'] for k,p in files.items()}
        comparison = paired.remote(matched()['val'],checkpoints)
        with (RESULT/variant/'paired.json').open('x') as out:
            json.dump(comparison,out,indent=2,allow_nan=False)
        print(comparison,flush=True)
    elif action=='val':
        if not 1<=count<=9 or not 1<=limit<=61000:
            raise ValueError('Invalid validation request')
        sha = json.loads((result/'bc.json').read_text())['sha256']
        folder = result/f'val_{limit}'
        folder.mkdir(exist_ok=True)
        names = list(representatives(groups()['val']))[:count]
        receipts = matched()['val']
        jobs = [(n,sha,limit,receipts[n]['latency']) for n in names if not (folder/(n+'.json')).exists()]
        for row in check.starmap(jobs,order_outputs=False):
            with (folder/(row['name']+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(row,flush=True)
    else:
        raise ValueError(action)
