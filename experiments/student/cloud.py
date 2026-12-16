"""Bounded Modal jobs. Run with PYTHONPATH=. modal run experiments/student/cloud.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from experiments.probes.modal_apps.bare_student import setup
from experiments.probes.modal_apps.expert import image as station_image
from experiments.probes.modal_apps.warp_runtime import kernels, vision_runtime
from experiments.probes.student_dataset import OUT_ROOT, SOURCE_ROOT
from experiments.student.split import representatives

app = modal.App('coforobo-visual-bc01')
data = modal.Volume.from_name('coforobo-bare')
weights = modal.Volume.from_name('coforobo-stereopatch')
run = modal.Volume.from_name('coforobo-visual-warp41-rgbd-av1', create_if_missing=True)
mounts: dict = {'/data':data, '/weights':weights, '/student':run, '/warp-cache':kernels}
ROOT = Path('/student')
SOURCE = Path(SOURCE_ROOT)/'episodes'
STUDENT = Path(OUT_ROOT)/'episodes'
OUT = Path('out/student_warp41')
SPLIT = Path(__file__).with_name('split_warp41.json')
EXPERT = 'out/expert/fit01/checkpoint_0024.pt'


def code(image):
    return (image.add_local_dir('experiments','/app/experiments',ignore=['**/__pycache__/**'])
            .add_local_file(EXPERT, '/expert.pt'))


station_image = code(station_image)
vision_base = vision_runtime().pip_install('transformers==5.27.1','defm==1.1.0')


def vision_image(base):
    return code(base.add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
                .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
                .add_local_dir('data/equipment','/app/data/equipment')
                .add_local_file('out/pickup.xml','/app/out/pickup.xml'))


gpu = vision_image(vision_base)


def groups():
    path = SPLIT if modal.is_local() else Path('/app/experiments/student')/SPLIT.name
    if not path.exists():
        raise FileNotFoundError('Run python -m experiments.student.split after the Modal export')
    return json.loads(path.read_text())


def check(name):
    from coforobo.util import digest
    row = next(g[name] for g in groups().values() if name in g)
    info = json.loads((STUDENT/name/'info.json').read_text())
    if (info.get('renderer')!='warp' or info.get('sensor')!='cuda' or info.get('depth_source')!='simulator'
            or info.get('depth_encoding')!='av1-gray-log-mm-v1'
            or info['schema'] != 'bare-student-rgbd-1' or info['episode'] != name
            or any(info[k] != v for k,v in row.items())
            or info['source']['result_sha256'] != digest(SOURCE/name/'result.json')):
        raise ValueError(f'Bad provenance: {name}')
    return info


@app.function(image=station_image,gpu='L4',cpu=1, memory=6144, volumes=mounts, timeout=900, max_containers=2, retries=0)
def compatibility(name: str, physical: bool):
    setup()
    import numpy as np

    from coforobo.expert.reference import build_fixed_reference
    from coforobo.scripts.eval_expert import evaluate
    start = time.monotonic()
    info = check(name)
    path = ROOT/'refs'/(name+'.npz')
    from coforobo.lerobot21 import Recording
    with np.load(SOURCE/name/'world.npz') as world:
        rec = Recording(STUDENT/name)
        nominal = world['nominal'].astype('f')
        idx = rec.decisions[:,None]+np.arange(0,100,10)
        np.testing.assert_array_equal(rec.actions,nominal[idx.clip(max=len(nominal)-1)])
    if not path.exists():
        tmp = Path('/tmp')/(name+'.npz')
        tmp.unlink(missing_ok=True)
        try:
            build_fixed_reference(SOURCE/name, destination=tmp)
        except ValueError as exc:
            return dict(name=name, rejected=str(exc))
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('xb') as f:
            f.write(tmp.read_bytes())
        tmp.unlink()
        run.commit()
    with np.load(path) as a:
        delta = np.abs(a['nominal']-nominal)
    row = dict(name=name, samples=info['samples'], peak_rad=float(delta.max()), mean_rad=float(delta.mean()))
    if physical:
        row['physical'] = evaluate(path, Path('/expert.pt'))
    row['seconds'] = time.monotonic()-start
    return row


@app.function(image=gpu, gpu='L4', cpu=3, memory=14336, volumes=mounts, timeout=300, max_containers=6, retries=0)
def features(name: str):
    setup()
    from experiments.student.vision import cache
    report = cache(STUDENT/name, ROOT/'cache', check(name))
    run.commit()
    return report


def batch(fn, args, folder):
    dest = OUT/folder
    dest.mkdir(exist_ok=True, parents=True)
    missing = [a for a in args if not (dest/(a[0]+'.json')).exists()]
    for result in fn.starmap(missing, order_outputs=False):
        with (dest/(result['name']+'.json')).open('x') as out:
            json.dump(result,out,indent=2,allow_nan=False)
        print(result['name'],result.get('seconds'),result.get('rejected'),result.get('accepted'),
              result.get('failure'),flush=True)


@app.function(image=gpu, gpu='L4', cpu=4, memory=24576, volumes=mounts, timeout=1600, retries=0)
def train_actor(stage: str, epochs: int, labels: list[str]):
    setup()
    import tempfile

    from experiments.student.fit import fit
    parts = groups()
    if set(labels)-parts['train'].keys() or stage not in ('bc','dagger') or bool(labels) != (stage=='dagger'):
        raise ValueError('Bad train membership')
    dest = ROOT/(stage+'.pt')
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp)/'actor.pt'
        report = fit(ROOT,parts,checkpoint,epochs,labels)
        blob = checkpoint.read_bytes()
    dest.write_bytes(blob)
    (ROOT/(stage+'.json')).write_text(json.dumps(report,allow_nan=False))
    run.commit()
    return report,blob


@app.function(image=gpu, gpu='L4', cpu=3, memory=14336, volumes=mounts, timeout=600, max_containers=6, retries=0)
def physical(name: str, stage: str):
    setup()
    from experiments.student.physical import rollout
    from experiments.student.vision import models
    models()
    split = groups()
    key = 'bc' if stage in ('pilot','collect','val') else stage
    if stage == 'collect' and name not in split['train']:
        raise ValueError('Cannot collect from held-out data')
    domain = json.loads((SOURCE/name/'result.json').read_text())['domain']
    pending = ROOT/'rollins'/(name+'.pt') if stage == 'collect' else None
    if pending:
        pending.parent.mkdir(exist_ok=True,parents=True)
        if pending.exists():
            return json.loads(pending.with_suffix('.json').read_text())
    start = time.monotonic()
    row = rollout(domain, ROOT/(key+'.pt'),pending,limit=400 if stage == 'pilot' else 61000)
    row.update(name=name, stage=stage,seconds=time.monotonic()-start)
    if pending:
        pending.with_suffix('.json').write_text(json.dumps(row))
        run.commit()
    return row


@app.function(image=gpu,gpu='L4',cpu=1, memory=8192, volumes=mounts, timeout=900, max_containers=2,retries=0)
def relabel(name: str):
    import os
    os.environ['MUJOCO_GL'] = os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
    setup()
    import torch

    from experiments.student.physical import correction
    if name not in groups()['train']:
        raise ValueError('Cannot label held-out data')
    path = ROOT/'labels'/(name+'.pt')
    report = path.with_suffix('.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    if report.exists():
        return json.loads(report.read_text())
    record = torch.load(ROOT/'rollins'/(name+'.pt'),map_location='cpu',weights_only=True)
    end = len(record['ticks'])-1
    queries, verified = [], []
    for i in sorted({min(k,end) for k in (1,5,15,end)}-{0}):
        result, item = correction(ROOT/'refs'/(name+'.npz'),record,i)
        queries.append(result)
        if item:
            verified.append(item)
    if verified:
        with path.open('xb') as f:
            torch.save({k:torch.stack([item[k] for item in verified]) for k in verified[0]},f)
    row = dict(name=name, queries=queries,accepted=len(verified))
    report.write_text(json.dumps(row))
    run.commit()
    return row


@app.function(image=gpu, gpu='L4',cpu=3,memory=16384,volumes=mounts,timeout=300,retries=0)
def offline():
    setup()
    from experiments.student.fit import load_group, load_student, metrics
    test = load_group(ROOT,groups()['test'])
    return {stage:metrics(load_student(ROOT/(stage+'.pt')),test) for stage in ('bc','dagger')}


@app.local_entrypoint()
def main(action: str='pilot'):
    parts = groups()
    train, val = [list(representatives(parts[k])) for k in ('train','val')]
    if action in ('roll_pilot','collect','labels','val','test','offline'):
        selected = [n for n in train if (OUT/'compat'/(n+'.json')).exists() and
                    json.loads((OUT/'compat'/(n+'.json')).read_text()).get('physical',{}).get('completed')][:8]
        if action == 'roll_pilot':
            batch(physical,[(selected[0],'pilot')],'smoke')
        elif action == 'collect':
            if len(selected) != 8:
                raise ValueError('Need eight verified training scenes')
            batch(physical,[(n,'collect') for n in selected],'collect')
        elif action == 'labels':
            batch(relabel,[(n,) for n in selected],'labels')
        elif action == 'val':
            batch(physical,[(n,'val') for n in val],'val')
        elif action == 'test':
            if not all((OUT/(k+'.pt')).exists() for k in ('bc','dagger')):
                raise ValueError('Freeze both models first')
            cases = [(name, key) for name in representatives(parts['test']) for key in ('bc','dagger')]
            for key in ('bc','dagger'):
                (OUT/(key+'_test')).mkdir(exist_ok=True)
            cases = [(n,k) for n,k in cases if not (OUT/(k+'_test')/(n+'.json')).exists()]
            for row in physical.starmap(cases,order_outputs=False):
                file = OUT/(row['stage']+'_test')/(row['name']+'.json')
                with file.open('x') as out:
                    json.dump(row,out,indent=2,allow_nan=False)
                print(row['name'],row['stage'],row['elapsed_ms'],row['failure'],flush=True)
        elif action == 'offline':
            (OUT/'test.json').write_text(json.dumps(offline.remote(),indent=2))
    elif action in ('bc','dagger'):
        names = []
        if action == 'dagger':
            names = [name for name in train if (OUT/'labels'/(name+'.json')).exists()
                     and json.loads((OUT/'labels'/(name+'.json')).read_text())['accepted']]
            if not names:
                raise ValueError('No verified recoveries')
        report, blob = train_actor.remote(action, 5 if names else 24, names)
        (OUT/(action+'.pt')).write_bytes(blob)
        (OUT/(action+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
        print(report['validation'],flush=True)
    elif action == 'pilot':
        batch(compatibility, [(n,True) for n in train[:2]+val[:1]], 'compat')
    elif action == 'compat':
        batch(compatibility, [(n,True) for n in train+val], 'compat')
    elif action == 'variants':
        names = [name for key in ('train','val') for name in parts[key] if name not in train+val]
        batch(compatibility, [(n,True) for n in names], 'compat')
    elif action == 'compat_test':
        if not (OUT/'dagger.pt').exists():
            raise ValueError('Freeze both models first')
        batch(compatibility, [(n,True) for n in parts['test']], 'compat')
    elif action == 'vision':
        batch(features, [(train[0],)], 'features')
    elif action == 'cache':
        pilot = json.loads((OUT/'features'/(train[0]+'.json')).read_text())
        estimate = (pilot['seconds']+15)*118*.00032
        print('cache estimate USD',estimate,flush=True)
        if not 0 < estimate < 5:
            raise ValueError('Over cache budget')
        batch(features, [(n,) for group in parts.values() for n in group], 'features')
    else:
        raise ValueError(action)
