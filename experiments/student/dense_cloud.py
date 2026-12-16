"""Paid train/val only. Native, unpooled RGB-D tokens and delayed motor packets."""
from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import modal

from experiments.student.scene_cloud import DEST, SOURCE, groups, image, matched, mounts, run

app = modal.App('coforobo-dense08')
OUT = Path('out/student08')
BANK = DEST/'dense08'


@app.function(image=image,gpu=['L4','A10G','A100'],cpu=4,memory=12288,volumes=mounts,
              max_containers=10,timeout=300,retries=0)
def cache(name,receipt):
    import torch

    from experiments.probes.modal_apps.bare_student import load_las2, setup
    setup()
    from experiments.student.dense_data import collect, setup_threads
    setup_threads()
    if name not in groups()['train'] and name not in groups()['val']:
        raise ValueError('Not a development episode')
    if receipt['latency']['name']!=name:
        raise ValueError('Wrong latency receipt')
    dest = BANK/(name+'.pt')
    log = dest.with_suffix('.json')
    if log.exists():
        row = json.loads(log.read_text())
        if row['source']!=receipt['latency']['sha256'] or hashlib.sha256(dest.read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError('Stale cache')
        return row
    start = time.monotonic()
    domain = json.loads((SOURCE/name/'result.json').read_text())['domain']
    item = collect(DEST,domain,receipt,load_las2())
    raw = io.BytesIO()
    torch.save(item,raw)
    blob = raw.getvalue()
    row = dict(name=name,source=receipt['latency']['sha256'],sha256=hashlib.sha256(blob).hexdigest(),
               path=dest.name,shape=list(item['vision'].shape),seconds=time.monotonic()-start)
    BANK.mkdir(exist_ok=True,parents=True)
    dest.write_bytes(blob)
    log.write_text(json.dumps(row))
    run.commit()
    return row


def receipts(parts,folder):
    wanted = set(parts['train'])|set(parts['val'])
    if {p.stem for p in folder.glob('*.json')}!=wanted:
        raise ValueError('Need every matched cache, and no others')
    records = {}
    for key,subset in parts.items():
        records[key] = {}
        for name,info in subset.items():
            row = json.loads((folder/(name+'.json')).read_text())
            if row['source']!=info['latency']['sha256'] or row['name']!=name or row['shape']!=[96,192,817]:
                raise ValueError('Mismatched cache '+name)
            records[key][name] = row
    return records


@app.function(image=image,gpu=['A100','A10G','L4'],cpu=4,memory=19456,volumes=mounts,timeout=900,retries=0)
def train(records,streaming,archive):
    import tempfile

    from experiments.student.dense_fit import fit
    run.reload()
    for part in ('train','val'):
        if set(records[part])-set(groups()[part]):
            raise ValueError('Invalid split')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'actor.pt'
        report = fit(BANK,records,path,streaming=streaming,archive=archive)
        blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    (BANK/(sha+'.pt')).write_bytes(blob)
    run.commit()
    return dict(**report,sha256=sha),blob


@app.function(image=image,gpu=['A10G','L4','A100'],cpu=2,memory=11264,volumes=mounts,
              max_containers=3,timeout=360,retries=0)
def check(name,sha,receipt):
    import tempfile

    import torch

    from experiments.probes.modal_apps.bare_student import setup
    setup()
    from experiments.student.physical import rollout
    if name not in groups()['val']:
        raise ValueError('Only validation')
    model = BANK/(sha+'.pt')
    if hashlib.sha256(model.read_bytes()).hexdigest()!=sha:
        raise ValueError('Checkpoint mismatch')
    domain = json.loads((SOURCE/name/'result.json').read_text())['domain']
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp)/'trace.pt'
        result = rollout(domain,model,trace,limit=8500,dense=True)
        from experiments.student.drive_fit import load_item
        logs = torch.load(trace,weights_only=True,map_location='cpu')
        # Load the comparison history strictly after execution.
        baseline = load_item(BANK,receipt)
        n = len(logs['sensors'])
        diff = logs['sensors'][:,-45:]-baseline['sensors'][:n,-45:]
        drift = {i:float(diff[i,17:24].abs().max()*1000) for i in [0,1,3,5,10,20,40,60,80] if i<n}
    return dict(**result,name=name,sha256=sha,limit=8500,left_drift_mrad=drift)


@app.function(image=image,cpu=3,memory=8192,volumes=mounts,timeout=240,retries=0)
def reference_scores(records,old,checkpoints):
    import torch

    from coforobo.policy.scene_student import load_scene
    from coforobo.policy.visual_student import JOINTS
    from experiments.student.dense_fit import data_from_cache
    from experiments.student.drive_fit import load_item
    torch.set_num_threads(2)
    if set(records)!=set(old) or set(records)-set(groups()['val']):
        raise ValueError('Validation only')
    data = data_from_cache(BANK,records,'cpu')
    # Archived backbones only have their original 4x5 rendered observations.
    # Compare on the same labels and recomputed motor readings; not a controlled
    # ablation of just the resolution or training duration.
    frames = []
    for name in sorted(old):
        item = load_item(DEST,old[name])
        frames.append(item['vision'][:96].clone())
    vision = torch.cat(frames)
    h,s = data['history'],data['sensors']
    first = torch.arange(len(h))//96
    results = {}
    with torch.inference_mode():
        for variant,sha in checkpoints.items():
            path = DEST/'scene07'/(sha+'.pt')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                raise ValueError('Wrong baseline weights')
            model = load_scene(path,'cpu')
            v = torch.cat([model.tokens(x,y) for x,y in zip(vision.split(96),s.split(96),strict=True)])
            context = model.scene(vision[::96])[first]
            out = torch.cat([model.decode(v[i],c,s[i,-45:]) for i,c in zip(h.split(96),context.split(96),strict=True)])
            error = (data['target']-out).abs()*1000
            results[variant] = dict(sha256=sha,n=len(h),mae100=float(error[:,4,JOINTS].mean()),
                                    mae300=float(error[:,14,JOINTS].mean()),
                                    first_arm_mae=float(error[::96,4,17:24].mean()))
    return results


@app.local_entrypoint()
def main(action: str='pilot',streaming: bool=False,archive: bool=False):
    # Same input cache, separate weights and physical traces.
    if streaming and archive:
        raise ValueError('Choose either 09 or 10')
    result = OUT.with_name('student10') if archive else OUT.with_name('student09') if streaming else OUT
    result.mkdir(exist_ok=True,parents=True)
    parts = matched()
    folder = OUT/'cache'
    folder.mkdir(exist_ok=True,parents=True)
    if action in ('pilot','cache'):
        rows = list((parts['train']|parts['val']).items())
        if action=='pilot':
            rows = rows[:1]
        jobs = [(name,info) for name,info in rows if not (folder/(name+'.json')).exists()]
        for row in cache.starmap(jobs,order_outputs=False):
            with (folder/(row['name']+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(row['name'],row['shape'],round(row['seconds'],1),flush=True)
        return
    data = receipts(parts,folder)
    if action=='train':
        dest = result/'bc.pt'
        if dest.exists():
            raise FileExistsError(dest)
        report,blob = train.remote(data,streaming,archive)
        if hashlib.sha256(blob).hexdigest()!=report['sha256']:
            raise ValueError('Bad checkpoint download')
        dest.write_bytes(blob)
        report['cache'] = {k:{name:r['sha256'] for name,r in v.items()} for k,v in data.items()}
        with dest.with_suffix('.json').open('x') as out:
            json.dump(report,out,indent=2,allow_nan=False)
        print(report['validation'],flush=True)
    elif action=='baselines':
        sha = {}
        for key in ('stereopatch','flat','first','direct'):
            folder = Path('out/student07') if key=='stereopatch' else Path('out/student07')/key
            info = json.loads((folder/'bc.json').read_text())
            if info['names']['val']!=list(parts['val']):
                raise ValueError('Mismatched baseline')
            sha[key] = info['sha256']
        scores = reference_scores.remote(data['val'],parts['val'],sha)
        with (OUT/'baselines.json').open('x') as out:
            json.dump(scores,out,indent=2,allow_nan=False)
        print(scores,flush=True)
    elif action=='val':
        sha = json.loads((result/'bc.json').read_text())['sha256']
        dest = result/'val_8500'
        dest.mkdir(exist_ok=True)
        names = list(data['val'])[:3]
        jobs = [(n,sha,data['val'][n]) for n in names if not (dest/(n+'.json')).exists()]
        for row in check.starmap(jobs,order_outputs=False):
            with (dest/(row['name']+'.json')).open('x') as out:
                json.dump(row,out,indent=2,allow_nan=False)
            print(row,flush=True)
    else:
        raise ValueError(action)
