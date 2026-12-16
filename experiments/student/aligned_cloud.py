"""Regenerate aligned training labels on Modal. No test trajectories are exported."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, SOURCE, gpu, groups, run
from experiments.student.cloud import mounts as vision_mounts
from experiments.student.contact_cloud import prefix
from experiments.student.contact_report import CKPT, select
from experiments.student.contact_report import ROOT as FIT
from experiments.student.ppo_cloud import mounts, replay_setup

app = modal.App('coforobo-aligned03')
OUT = Path('out/student03')
DEST = ROOT/'aligned03'


@app.function(image=gpu,gpu='L4',cpu=1,memory=6144,volumes=mounts,max_containers=2,timeout=900,retries=0)
def generate(name: str,index: int,weights: bytes):
    import numpy as np
    import torch

    replay_setup()
    from experiments.student.aligned import record
    parts=groups()
    if name not in parts['train'] and (index or name not in parts['val']):
        raise ValueError('Not a training scene')
    folder=DEST/('corrections' if index else 'staging')
    folder.mkdir(exist_ok=True,parents=True)
    key=name+(f'_{index}' if index else '')
    report=folder/(key+'.json')
    sha=hashlib.sha256(weights).hexdigest()
    if report.exists():
        cached=json.loads(report.read_text())
        if cached['sha256']!=sha:
            raise ValueError('Different teacher')
        return cached
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint=Path(tmp)/'contact.pt'
        checkpoint.write_bytes(weights)
        path=bc=None
        if index:
            path=Path(tmp)/'prefix.npz'
            prefix(name,path)
            bc=torch.load(ROOT/'rollins'/(name+'.pt'),weights_only=True,map_location='cpu')
        row,item=record(ROOT/'refs'/(name+'.npz'),checkpoint,'/expert.pt',path,index,bc)
        row.update(key=key,name=name,index=index,sha256=sha,seconds=time.monotonic()-start)
        if item is not None:
            file=folder/(key+('.pt' if index else '.npz'))
            with file.open('wb') as f:
                if index:
                    torch.save(item,f)
                else:
                    np.savez(f,**item)
            row['data_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
        report.write_text(json.dumps(row,allow_nan=False))
        run.commit()
        return row


@app.function(image=gpu,gpu='L4',cpu=1,memory=5120,volumes=vision_mounts,max_containers=2,timeout=900,retries=0)
def check(name: str,stride: int,delayed: bool=False):
    import numpy as np

    replay_setup()
    from experiments.student.aligned import replay
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    with np.load(DEST/'staging'/(name+'.npz')) as a:
        audit,q=replay(domain,a['desired'],a['trim'],stride,delayed=delayed)
        return dict(name=name,key=name,stride=stride,audit=audit,failure=audit.get('failure'),
                    final_error=float(abs(q-a['end_q']).max()),exact=bool(np.array_equal(q,a['end_q'])))


@app.function(image=gpu,gpu='L4',cpu=2,memory=10240,volumes=vision_mounts,max_containers=18,timeout=600,retries=0)
def features(name: str,sha: str,shared: bool=False):
    import cv2
    import numpy as np
    import torch

    from experiments.probes.modal_apps.bare_student import load_las2, setup
    setup()
    from coforobo.env.bare import BareStation
    from coforobo.perception import stereo_rgbd as stereo
    from experiments.probes.bare_student import _encode_rgb, decode_rgb, stereo_batches
    from experiments.probes.stereo_inference import depth_batches, shared_las2
    from experiments.student.vision import encode
    start=time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder=DEST/'cache'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(name+'.pt')
    report=path.with_suffix('.json')
    if report.exists():
        row=json.loads(report.read_text())
        if row['sha256']!=sha:
            raise ValueError('Different teacher')
        return row
    stage=DEST/'staging'/(name+'.npz')
    if not stage.with_suffix('.json').exists():
        run.reload()
    meta=json.loads(stage.with_suffix('.json').read_text())
    if not meta['accepted'] or meta['sha256']!=sha or hashlib.sha256(stage.read_bytes()).hexdigest()!=meta['data_sha256']:
        raise ValueError(name)
    with np.load(stage) as a:
        q,h,fill=a['render_q'],a['render_fields'],a['render_fill']
        item={k:torch.from_numpy(a[k]) for k in ('sensors','ticks','desired','trim')}
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    cfg=BareStation.from_record(domain)
    model,_=cfg.build(fixed=True)
    g=stereo.Geometry()
    def render(eyes,i):
        rng=np.random.default_rng([cfg.seed,4242,i*100])
        return eyes.pair(q[i],h[i],float(fill[i]),i*100,cfg.noise,rng)

    tokens=[]
    rgb,depth=[],[]
    wait=0.
    with stereo_batches(model,g,render,len(q),1,4) as batches:
        las=shared_las2() if shared else load_las2()
        ready=time.monotonic()
        for left,d,ok in depth_batches(batches,las,shared=shared):
            wait+=time.monotonic()-ready
            valid=ok & (d>0)
            mm=np.zeros_like(d,dtype=np.uint16)
            mm[valid]=np.clip(np.rint(stereo.FOCAL*stereo.BASELINE*1000/d[valid]),1,65535).astype(np.uint16)
            depth.extend(mm[:,:,g.margin:])
            rgb.extend(decode_rgb(_encode_rgb(x[:,g.margin:])) for x in left)
            if len(rgb)==16:
                tokens.append(encode(np.stack(rgb),np.stack(depth),g.describe()))
                rgb,depth=[],[]
            ready=time.monotonic()
    if rgb:
        tokens.append(encode(np.stack(rgb),np.stack(depth),g.describe()))
    item['vision']=torch.cat(tokens)
    if item['vision'].shape!=(len(item['ticks']),20,817) or item['sensors'].shape!=(len(q),2255):
        raise ValueError('Feature/decision mismatch')
    with path.open('wb') as f:
        torch.save(item,f)
    row=dict(key=name,sha256=sha,seconds=time.monotonic()-start,stereo_wait_seconds=wait,shared_las2=shared,frames=len(q),
             samples=len(item['desired']),data_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    report.write_text(json.dumps(row))
    run.commit()
    return row


@app.function(image=gpu,cpu=1,memory=4096,volumes=mounts,max_containers=12,timeout=240,retries=0)
def validate(items):
    import io

    import torch

    from experiments.student.aligned_data import example
    torch.set_num_threads(1)
    results=[]
    for key,correction,sha in items:
        folder=DEST/('corrections' if correction else 'cache')
        blob=(folder/(key+'.pt')).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=sha:
            raise ValueError(f'Corrupt artifact: {key}')
        item=torch.load(io.BytesIO(blob),weights_only=True,map_location='cpu')
        if not all(torch.isfinite(v).all() for v in item.values()):
            raise ValueError(f'Non-finite samples in {key}')
        if correction:
            _,y=example(item)
            if not y['valid'].all() or len(item['desired'])!=300:
                raise ValueError('Truncated correction')
        else:
            ticks=item['ticks']
            if (not torch.equal(ticks,torch.arange(int(ticks[0]),len(item['desired']),100))
                    or not torch.equal(item['desired'][ticks-1],item['sensors'][:,-45:])
                    or float(item['desired'].diff(dim=0).abs().max())>.004):
                raise ValueError('Bad alignment or command slew')
            for k in (0,len(ticks)//2,len(ticks)-1):
                example(item,k)
        results.append(dict(key=key,data_sha256=sha,correction=correction,samples=len(item['desired'])))
    return results


def save(folder,rows):
    dest=OUT/folder
    dest.mkdir(exist_ok=True,parents=True)
    for row in rows:
        with (dest/(row['key']+'.json')).open('x') as out:
            json.dump(row,out,indent=2,allow_nan=False)
        print(row['key'],row.get('seconds'),row.get('exact'),row.get('failure'),flush=True)


@app.local_entrypoint()
def main(action: str='pilot',shared: bool=False):
    parts=groups()
    selected=select(FIT,parts['val'])
    weights=(FIT/selected/CKPT).read_bytes()
    samples=[next(n for n in parts['train'] if n.startswith('ep'+k+'_')) for k in ('0000','0025')]
    if action in ('pilot','generate','correct'):
        names=samples if action=='pilot' else sorted(parts['train']|parts['val'])
        folder='staging'
        cases=[(n,0) for n in names]
        if action=='correct':
            folder='corrections'
            cases=[]
            for path in sorted(Path('out/student01/collect').glob('*.json')):
                end=json.loads(path.read_text())['decisions']-1
                cases.extend((path.stem,i) for i in sorted({5,15,min(21,end),end}))
        jobs=[(n,i,weights) for n,i in cases if not (OUT/folder/(n+(f'_{i}' if i else '')+'.json')).exists()]
        save(folder,generate.starmap(jobs,order_outputs=False))
        return
    if action=='verify':
        items=[]
        for folder in ('cache','corrections'):
            for path in sorted((OUT/folder).glob('*.json')):
                row=json.loads(path.read_text())
                if row.get('accepted',True) and not (OUT/'verified'/path.name).exists():
                    items.append((row['key'],folder=='corrections',row['data_sha256']))
        for rows in validate.map([items[j:j+8] for j in range(0,len(items),8)],order_outputs=False):
            save('verified',rows)
        return
    if action in ('vision','cache'):
        sha=hashlib.sha256(weights).hexdigest()
        names=samples[:1] if action=='vision' else sorted(parts['train']|parts['val'])
        def jobs():
            # The CPU exporter commits each episode before its local receipt.
            pending={n for n in names if not (OUT/'cache'/(n+'.json')).exists()}
            until=time.monotonic()+2400
            while pending:
                for name in sorted(pending):
                    path=OUT/'staging'/(name+'.json')
                    if path.exists() and path.stat().st_size:
                        if json.loads(path.read_text())['accepted']:
                            yield name,sha,shared
                        pending.remove(name)
                if pending:
                    if time.monotonic()>until:
                        raise TimeoutError(sorted(pending))
                    time.sleep(3)
        save('cache',features.starmap(jobs(),order_outputs=False))
        return
    if action=='delayed':
        from experiments.student.split import representatives
        jobs=[(n,20,True) for n in representatives(parts['val']) if not (OUT/action/(n+'.json')).exists()]
        save(action,check.starmap(jobs,order_outputs=False))
        return
    if action in ('exact','sparse'):
        jobs=[(n,1 if action=='exact' else 20) for n in samples if not (OUT/action/(n+'.json')).exists()]
        save(action,check.starmap(jobs,order_outputs=False))
        return
    raise ValueError(action)
