"""Paid jobs for causal, servo-aligned BC and on-policy correction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import ROOT, SOURCE, gpu, groups, mounts, run
from experiments.student.drive_report import collection, labels, queries
from experiments.student.ppo_cloud import replay_setup
from experiments.student.split import representatives

app=modal.App('coforobo-drive03')
OUT=Path('out/student03/learn')
MANIFEST=Path('out/student03/manifest.json')
MODELS=DEST/'learn'


def model_path(sha):
    path=MODELS/(sha+'.pt')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Checkpoint digest mismatch')
    return path


@app.function(image=gpu,cpu=1,memory=2048,volumes=mounts,timeout=140,retries=0)
def download(sha,offset):
    run.reload()
    return model_path(sha).read_bytes()[offset:offset+1024*1024]


@app.function(image=gpu,cpu=3,memory=12288,volumes=mounts,timeout=240,retries=0)
def survey(manifest):
    import time

    import torch

    from experiments.student.drive_fit import group_data
    torch.set_num_threads(2)
    t=time.monotonic()
    data=group_data(DEST,manifest['train'],'cpu')
    starts=torch.unique(data['history'][:,0][data['history'][:,0]==data['history'][:,-1]])
    d=data['target']
    print(len(starts),d.shape,'seconds',time.monotonic()-t,flush=True)
    for i in [0,1,3,5,10,15,20,25,30,35,40,45,50,55,60,75,95,125,155,220,300,410]:
        x=data['sensors'][starts+i,-45:]
        v=d[starts+i,4,:45]
        print(i, 'left std mrad/step, step std, right std, trim peak',*(round(float(a)*1000,3) for a in
            (x[:,17:24].std(0).max(),v[:,17:24].abs().max(),v[:,17:24].std(0).max(),x[:,31:38].std(0).max(),d[starts+i,:,45:].abs().max())),flush=True)
    for k in [4,14]:
        print('knot',k,'RMS',d[:,k].square().mean(0).sqrt().mul(1000).round(decimals=3).tolist(),flush=True)
    return dict(n=len(d),episodes=len(starts),seconds=time.monotonic()-t)


@app.function(image=gpu,gpu='L4',cpu=4,memory=24576,volumes=mounts,timeout=1400,retries=0)
def train(manifest,initial,receipts):
    import tempfile

    from experiments.student.drive_fit import fit, load_item
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint=Path(tmp)/'model.pt'
        start=model_path(initial) if initial else None
        key=hashlib.sha256(json.dumps([manifest,initial,receipts],sort_keys=True).encode()).hexdigest()
        report=MODELS/(key+'.json')
        if report.exists():
            cached=json.loads(report.read_text())
            model_path(cached['sha256'])
            return cached
        added=[load_item(DEST,r) for r in receipts]
        row=fit(DEST,manifest,checkpoint,6 if initial else 28,start,added)
        blob=checkpoint.read_bytes()
        row.update(sha256=hashlib.sha256(blob).hexdigest(),parent=initial,size=len(blob),key=key)
        MODELS.mkdir(parents=True,exist_ok=True)
        (MODELS/(row['sha256']+'.pt')).write_bytes(blob)
        report.write_text(json.dumps(row,allow_nan=False))
        run.commit()
        return row


@app.function(image=gpu,gpu='L4',cpu=3,memory=14336,volumes=mounts,max_containers=8,timeout=650,retries=0)
def run_case(name,part,stage,parent):
    import tempfile
    import time

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from experiments.student.physical import rollout
    from experiments.student.vision import models
    if part not in ('collect','val','test') or name not in groups()['train' if part=='collect' else part]:
        raise ValueError('Bad partition')
    start=time.monotonic()
    pending=None
    if part=='collect':
        if stage!='bc':
            raise ValueError('Only collect training BC states')
        pending=DEST/'rollins'/parent/(name+'.pt')
        pending.parent.mkdir(exist_ok=True,parents=True)
        if pending.with_suffix('.json').exists():
            return json.loads(pending.with_suffix('.json').read_text())
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    models()
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint=model_path(parent)
        trace=Path(tmp)/'trace.pt' if pending else None
        row=rollout(domain,checkpoint,trace,limit=4500 if pending else 61000,aligned=True)
        row.update(name=name,part=part,stage=stage,parent=parent,seconds=time.monotonic()-start)
        if pending and trace:
            record=trace.read_bytes()
            row['record']=hashlib.sha256(record).hexdigest()
            pending.write_bytes(record)
            pending.with_suffix('.json').write_text(json.dumps(row,allow_nan=False))
            run.commit()
    return row


@app.function(image=gpu,gpu='L4',cpu=1,memory=6144,volumes=mounts,max_containers=2,timeout=900,retries=0)
def correct(receipt,index,teacher):
    import tempfile

    import numpy as np
    import torch

    replay_setup()
    from experiments.student.aligned import record
    name=receipt['name']
    if name not in groups()['train'] or receipt['part']!='collect':
        raise ValueError('Teacher may query train only')
    parent=receipt['parent']
    source=DEST/'rollins'/parent/(name+'.pt')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=receipt['record']:
        raise ValueError('Changed BC roll-in')
    data=torch.load(source,map_location='cpu',weights_only=True)
    key=f'{name}_{index}'
    output=DEST/'fresh'/parent/(key+'.pt')
    output.parent.mkdir(exist_ok=True,parents=True)
    log=output.with_suffix('.json')
    if log.exists():
        return json.loads(log.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        prefix=Path(tmp)/'trace.npz'
        np.savez(prefix,ticks=data['ticks'],q=data['q'].numpy(),dq=data['dq'].numpy(),
                 commands=data['commands'].numpy(),ctrl=data['ctrl'].numpy())
        checkpoint=Path(tmp)/'teacher.pt'
        checkpoint.write_bytes(teacher)
        row,item=record(ROOT/'refs'/(name+'.npz'),checkpoint,'/expert.pt',prefix,index,data)
        row.update(name=name,index=index,key=key,parent=parent,record=receipt['record'],
                   teacher=hashlib.sha256(teacher).hexdigest())
        if item:
            with output.open('wb') as f:
                torch.save(item,f)
            row.update(sha256=hashlib.sha256(output.read_bytes()).hexdigest(),path=str(output.relative_to(DEST)))
        log.write_text(json.dumps(row,allow_nan=False))
        run.commit()
    return row


def save(folder,row):
    dest=OUT/folder
    dest.mkdir(exist_ok=True,parents=True)
    key=row.get('key',row['name'])
    with (dest/(key+'.json')).open('x') as out:
        json.dump(row,out,indent=2,allow_nan=False)
    print(folder,key,row.get('elapsed_ms'),row.get('accepted'),row.get('failure'),flush=True)


@app.local_entrypoint()
def main(action: str='survey'):
    manifest=json.loads(MANIFEST.read_text())
    if action=='survey':
        print(survey.remote(manifest))
        return
    if action in ('collect','val','test'):
        names=collection(manifest) if action=='collect' else list(representatives(groups()[action]))
        stages=['bc','dagger'] if action=='test' else ['bc']
        jobs=[]
        for stage in stages:
            parent=json.loads((OUT/(stage+'.json')).read_text())['sha256']
            folder=stage+'_'+action
            jobs.extend((n,action,stage,parent) for n in names if not (OUT/folder/(n+'.json')).exists())
        for row in run_case.starmap(jobs,order_outputs=False):
            save(row['stage']+'_'+action,row)
        return
    if action=='labels':
        teacher=Path('out/expert/fit03/83/checkpoint_0040.pt').read_bytes()
        if hashlib.sha256(teacher).hexdigest()!=manifest['teacher_sha256']:
            raise ValueError('Wrong contact policy')
        jobs=[]
        for name in collection(manifest):
            row=json.loads((OUT/'bc_collect'/(name+'.json')).read_text())
            jobs.extend((row,i,teacher) for i in queries(row) if not (OUT/'labels'/f'{name}_{i}.json').exists())
        for row in correct.starmap(jobs,order_outputs=False):
            save('labels',row)
        return
    if action in ('bc','dagger'):
        checkpoint=OUT/(action+'.pt')
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        parent=None
        rows=[]
        if action=='dagger':
            parent=hashlib.sha256((OUT/'bc.pt').read_bytes()).hexdigest()
            rows=[r for r in labels(OUT,manifest) if r['accepted']]
        info=train.remote(manifest,parent,rows)
        info['manifest']=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        checkpoint.with_suffix('.json').write_text(json.dumps(info,indent=2,allow_nan=False))
        print('Saved on Modal:',info['sha256'],flush=True)
        blob=b''.join(download.starmap([(info['sha256'],i) for i in range(0,info['size'],1024*1024)]))
        if hashlib.sha256(blob).hexdigest()!=info['sha256']:
            raise ValueError('Failed actor download')
        with checkpoint.open('xb') as f:
            f.write(blob)
        print(info['validation'])
        return
    raise ValueError(action)
