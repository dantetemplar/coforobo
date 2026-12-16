"""Student-side proprioceptive replay with real camera latency, on train/val only."""
from __future__ import annotations

import hashlib
import json

import modal

from experiments.student.aligned_cloud import DEST
from experiments.student.cloud import SOURCE, gpu, groups, mounts, run
from experiments.student.drive_cloud import MANIFEST, OUT, download, run_case, save, train
from experiments.student.drive_cloud import app as trainer
from experiments.student.ppo_cloud import replay_setup
from experiments.student.split import representatives

app=modal.App('coforobo-drive-latency')
app.include(trainer)


@app.function(image=gpu,gpu='L4',cpu=1,memory=5376,volumes=mounts,max_containers=2,timeout=900,retries=0)
def simulate(name,receipt):
    import io

    import numpy as np
    import torch

    replay_setup()
    from coforobo_h2 import drives

    from coforobo.audit.bare_score import evaluate
    from coforobo.env.bare import BareStation
    from coforobo.policy.pickup_bc import park
    from coforobo.scene.grind import CycleError
    from experiments.student.aligned import command_stream
    from experiments.student.drive_fit import load_item
    from experiments.student.physical import DriveCell, history
    torch.set_num_threads(1)
    if name not in groups()['train'] and name not in groups()['val']:
        raise ValueError('Never generate test labels')
    dest=DEST/'latency'/(name+'.pt')
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.with_suffix('.json').exists():
        return json.loads(dest.with_suffix('.json').read_text())
    item=load_item(DEST,receipt)
    domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    cfg=BareStation.from_record(domain)
    m,bed=cfg.build(fixed=True)
    drives.apply(m)
    initial=park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()]=.82
    c=DriveCell(cfg,m,bed,initial)
    goal=initial.copy()
    stream=command_stream(item['desired'].numpy(),item['trim'].numpy(),initial[c.pos],cfg.rgb_lag_ms,20)
    noise=np.random.default_rng([cfg.seed,312])
    inputs,trims=[],[]
    failure=None
    for t,(target,trim) in enumerate(stream):
        if t%100==cfg.rgb_lag_ms:
            inputs.append(history(c,noise))
        goal[c.pos]=target
        c.trim=trim
        trims.append(trim)
        try:
            failure=c.step(goal)
        except (CycleError,ValueError,FloatingPointError) as exc:
            failure=str(exc)
        if failure:
            break
    audit=evaluate(c,str(failure) if failure else None)
    row=dict(name=name,audit=audit,accepted=bool(audit['physical']),source=receipt['sha256'])
    if row['accepted']:
        if len(inputs)!=len(item['ticks']) or len(c.commands)!=receipt['samples']:
            raise ValueError('Wrong number of samples')
        ys=torch.tensor(np.asarray(c.commands),dtype=torch.float32)
        xs=torch.stack(inputs)
        if not torch.equal(ys[item['ticks']-1],xs[:,-45:]):
            raise ValueError('Input command alignment')
        block=dict(sensors=xs,desired=ys,trim=torch.tensor(np.asarray(trims),dtype=torch.float32))
        buf=io.BytesIO()
        torch.save(block,buf)
        dest.write_bytes(buf.getvalue())
        row.update(sha256=hashlib.sha256(buf.getvalue()).hexdigest(),path=str(dest.relative_to(DEST)),
                   first_mrad=float((xs[0,-45:]-item['sensors'][0,-45:]).abs().max()*1000))
    dest.with_suffix('.json').write_text(json.dumps(row,allow_nan=False))
    run.commit()
    return row


@app.local_entrypoint()
def main(action: str='latency'):
    parts=groups()
    manifest=json.loads(MANIFEST.read_text())
    group=manifest['train']|manifest['val']
    names=[n for k in ('train','val') for n in representatives(parts[k])]
    if action=='latency':
        folder=OUT/'latency'
        folder.mkdir(exist_ok=True)
        todo=[(n,group[n]) for n in names if not (folder/(n+'.json')).exists()]
        for row in simulate.starmap(todo,order_outputs=False):
            with (folder/(row['name']+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(row['name'],row['accepted'],row['audit'].get('failure'),flush=True)
        return
    if action=='matched':
        dest=OUT/'matched.pt'
        if dest.exists():
            raise FileExistsError(dest)
        sub=dict(manifest)
        for part in ('train','val'):
            sub[part]={}
            for n in representatives(parts[part]):
                row=json.loads((OUT/'latency'/(n+'.json')).read_text())
                if row['name']!=n or row['accepted']!=row['audit']['physical']:
                    raise ValueError('Mismatched audit')
                if row['accepted']:
                    sub[part][n]=dict(group[n],latency=row)
        if not sub['train'] or not sub['val']:
            raise ValueError('Missing replay group')
        info=train.remote(sub,None,[])
        info.update(names={part:list(sub[part]) for part in ('train','val')},manifest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
        dest.with_suffix('.json').write_text(json.dumps(info,indent=2,allow_nan=False))
        print('Saved on Modal:',info['sha256'],flush=True)
        blob=b''.join(download.starmap([(info['sha256'],i)for i in range(0,info['size'],1024*1024)]))
        if hashlib.sha256(blob).hexdigest()!=info['sha256']:
            raise ValueError('Invalid download')
        dest.write_bytes(blob)
        return
    if action=='matched_val':
        sha=json.loads((OUT/'matched.json').read_text())['sha256']
        jobs=[(n,'val','matched',sha) for n in representatives(parts['val']) if not (OUT/'matched_val'/(n+'.json')).exists()]
        for row in run_case.starmap(jobs,order_outputs=False):
            save('matched_val',row)
        return
    raise ValueError(action)
