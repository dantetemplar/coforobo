"""CPU trials on the same station and referee as MotorField 04/05."""
from __future__ import annotations

import json
from pathlib import Path

import modal

from experiments.student.cloud import ROOT, SOURCE, gpu, groups, mounts, run
from experiments.student.ppo_cloud import replay_setup
from experiments.student.split import representatives

app=modal.App('coforobo-press06')
OUT=Path('out/student06')
BANK=ROOT/'press06b'
BASE='3ac8ad5ba58de74fcc2fc385fb975c187e7330fec6eaf269704a5b341cbe44d8'
MODEL=ROOT/'field04'/(BASE+'.npz')


def setup():
    import cv2
    import torch
    replay_setup()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


@app.function(image=gpu,cpu=1,memory=5500,volumes=mounts,max_containers=32,timeout=300,retries=0)
def capture(name,delta):
    setup()
    import numpy as np

    from experiments.student.press_run import bank
    if name.startswith('train_'):
        from dataclasses import asdict

        from coforobo.env.bare import BareStation
        seed=int(name.split('_')[1])
        if not 1427300000<=seed<1427300100:
            raise ValueError('Reserved training group')
        domain=asdict(BareStation.draw(seed))
    elif name in groups()['train']:
        domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    else:
        raise ValueError('Train only')
    dest=BANK/name
    dest.mkdir(exist_ok=True,parents=True)
    info=dest/'info.json'
    if not info.exists():
        if delta is not None:
            import io
            with np.load(io.BytesIO(delta)) as f:
                delta=f['delta']
        row=bank(domain,MODEL,dest,delta)
        row.update(name=name)
        info.write_text(json.dumps(row))
        run.commit()
    row=json.loads(info.read_text())
    calib=None
    if 445 in row['starts']:
        with np.load(dest/'445.npz') as data:
            calib=data['calib']
    return row,None if calib is None else calib.tolist()


@app.function(image=gpu.add_local_file('out/wbc_pickup_h2.xml','/app/out/wbc_pickup_h2.xml'),
              cpu=1,memory=4608,volumes=mounts,max_containers=32,timeout=300,retries=0)
def test_window(name,calib,config,stop):
    import io

    import numpy as np

    setup()
    from experiments.student.press_run import probe
    if name.startswith('train_'):
        from dataclasses import asdict

        from coforobo.env.bare import BareStation
        seed=int(name.split('_')[1])
        if not 1427300000<=seed<1427300300:
            raise ValueError('Unexpected training seed')
        domain=asdict(BareStation.draw(seed))
    elif name in groups()['train']:
        domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    else:
        raise ValueError('Only training windows may be restored')
    with np.load(io.BytesIO(calib)) as f:
        weights=dict(f)
    file='88.npz' if stop<40000 or config.pop('approach',False) else '445.npz'
    if config.pop('generate',False):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'445.npz'
            row,trace,samples=probe(domain,MODEL,None,weights,config,stop,cache=dest)
            if dest.exists():
                (BANK/name).mkdir(exist_ok=True,parents=True)
                (BANK/name/'445.npz').write_bytes(dest.read_bytes())
                run.commit()
            row.update(snapshot=dest.exists())
    else:
        row,trace,samples=probe(domain,MODEL,BANK/name/file,weights,config,stop)
        row.update(snapshot=file)
    b=io.BytesIO()
    np.savez_compressed(b,trace=trace,samples=samples)
    return dict(**row,name=name,config=config),b.getvalue()


@app.function(image=gpu.add_local_file('out/wbc_pickup_h2.xml','/app/out/wbc_pickup_h2.xml'),
              cpu=1,memory=8192,volumes=mounts,max_containers=32,timeout=600,retries=0)
def cycle(name,calib,config,sha):
    import hashlib
    import io
    from dataclasses import asdict

    import numpy as np

    setup()
    from coforobo.env.bare import BareStation
    from experiments.student.press_run import full
    path=ROOT/'field04'/(sha+'.npz')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError('Motor model mismatch')
    with np.load(io.BytesIO(calib)) as f:
        weights=dict(f)
    if name.startswith('fresh_'):
        domain=asdict(BareStation.draw(int(name.split('_')[1])))
    else:
        domain=json.loads((SOURCE/name/'result.json').read_text())['domain']
    row=full(domain,path,weights,config)
    return dict(**row,name=name,seed=domain['seed'],config=config,sha=sha,calib=hashlib.sha256(calib).hexdigest())


@app.local_entrypoint()
def main(action: str='bank',params: str='{}',count: int=9,stop: int=52000,part: str='window',sha: str=BASE):
    dest=OUT/action
    dest.mkdir(exist_ok=True,parents=True)
    names=list(representatives(groups()['train']))
    if action in ('bank2','hybrid'):
        delta=None
        if action=='hybrid':
            # Keep the local entrypoint numpy-free in the Modal CLI environment.
            delta=(OUT/'wide.npz').read_bytes()
            names=[f'train_{1427300000+i}' for i in range(count)]
        jobs=[(n,delta) for n in names if not (dest/(n+'.json')).exists()]
        for row,calib in capture.starmap(jobs,order_outputs=False):
            if calib is not None:
                (dest/(row['name']+'.calib')).write_text(json.dumps(calib))
            (dest/(row['name']+'.json')).write_text(json.dumps(row))
            print(row,flush=True)
        return
    config=json.loads(params)
    calib=(OUT/str(config.pop('calib','calibration.npz'))).read_bytes()
    if part in ('train','val','dev'):
        names=([f'fresh_{1427100000+i}' for i in range(count)] if part=='dev' else
               list(representatives(groups()[part]))[:count])
        jobs=[(n,calib,config,sha) for n in names if not (dest/(n+'.json')).exists()]
        for row in cycle.starmap(jobs,order_outputs=False):
            with (dest/(row['name']+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(row['name'],row['passed'],row['peak'],row['failure'],flush=True)
        return
    if part=='generate':
        config['generate']=True
        names=[f'train_{1427300100+i}' for i in range(count)]
    elif part in ('cached','cross'):
        names=[p.stem for p in sorted((OUT/'round1').glob('*.json')) if json.loads(p.read_text())['snapshot']
               and (part=='cached' or int(p.stem.split('_')[1])>=1427300160)][:count]
    elif part=='labs':
        names=[p.stem for p in sorted((OUT/'hybrid').glob('*.json'))
               if (88 if stop<40000 or config.get('approach') else 445) in json.loads(p.read_text())['starts']][:count]
    else:
        names=[n for n in names if stop<40000 or (OUT/'bank2'/(n+'.calib')).exists()][:count]
    cases=[(n,calib,config,stop) for n in names if not (dest/(n+'.json')).exists()]
    for row,blob in test_window.starmap(cases,order_outputs=False):
        n=row['name']
        if row['failure']!='fork mismatch':
            (dest/(n+'.npz')).write_bytes(blob)
        (dest/(n+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False))
        print(n,row['stop'],row['peak'],row['offset'],row['failure'],flush=True)
