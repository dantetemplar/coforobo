"""Bounded L4 jobs for the independent Teacher v5 reach curriculum. No automatic runs."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from experiments.probes.modal_apps.warp_runtime import collision_runtime, kernels, stock_runtime

NAME = 'coforobo-teacher-v5'
WORLDS = 2048
app = modal.App(NAME)
volume = modal.Volume.from_name(NAME,create_if_missing=True)
root = Path('/runs')
image = stock_runtime
if modal.is_local():
    import hashlib

    from coforobo.packed_ccd import PACKED
    from experiments.probes.warp_epa import CONVEX, FILE, FLAT_HASH, STOP_HASHES
    overlay = Path(os.environ.get('COFOROBO_EPA_OVERLAY','out/mjlab/epa/epa_guarded_flat_packed'))
    for file,expected in ((FILE,(STOP_HASHES['guarded'],)),(CONVEX,(FLAT_HASH,PACKED['collision_convex']))):
        if hashlib.sha256((overlay/file).read_bytes()).hexdigest() not in expected:
            raise ValueError('Teacher v5 requires --normals --stop guarded --flat')
    image = collision_runtime(stock_runtime,overlay)
image = (image.pip_install('greenlet==3.2.4').env({'PYOPENGL_PLATFORM':'egl','MKL_NUM_THREADS':'1'})
         .add_local_dir('experiments','/app/experiments',ignore=['**/__pycache__/**','**/*.mp4','**/*.png','**/*.jpg'])
         .add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment','/app/data/equipment'))
for asset in ('pickup.xml','wbc_holder.xml','wbc_pickup_h2.xml','wbc_station.xml',
              'cycle/scene.xml','cycle/grind.xml','cycle/carry.npz','pickup/pickup_bc.npz'):
    image = image.add_local_file('out/'+asset,'/app/out/'+asset)


def setup():
    os.chdir('/app')
    for robot in ('g1','h2'):
        path = Path('data')/robot
        if not path.exists():
            path.symlink_to(Path('/app/h2/src/coforobo_h2/assets')/robot,target_is_directory=True)


def check_training_worlds(worlds: int):
    if worlds!=WORLDS:
        raise ValueError(f'Teacher v5 PPO and evaluation require {WORLDS} worlds; use profile for sweeps')


def gpu_job(timeout: int):
    return app.function(image=image,gpu='L4',cpu=2,memory=12288,volumes={'/warp-cache':kernels,'/runs':volume},
                        retries=0,max_containers=1,scaledown_window=10,timeout=timeout)


@gpu_job(900)
def benchmark(worlds: int=WORLDS,steps: int=30):
    setup()
    from coforobo.expert.v5_train import run
    return run('benchmark',worlds,steps,1,4217)


@gpu_job(1200)
def profile(worlds: int=WORLDS,steps: int=30,trace: bool=False,large: bool=False):
    setup()
    from coforobo.expert.v5_profile import profile as measure
    if worlds==0:
        # One bounded sweep in a single warm GPU container, not concurrent jobs.
        import gc

        import torch
        reports = []
        large = large or os.environ.get('COFOROBO_CCD_PACKED')=='1'
        for n in ((512,1024,2048,4096) if large else (64,128,256,512)):
            try:
                result = measure(n,steps,trace and n==(512 if large else 256))
            except RuntimeError as exc:
                # Preserve earlier measurements on the first capacity limit.
                # Never turn solver overflow or a bad kernel into a valid run.
                if not (isinstance(exc,torch.cuda.OutOfMemoryError) or
                        str(exc).startswith('Failed to allocate ') and "device 'cuda:0'" in str(exc)):
                    raise
                return [*reports,dict(worlds=n,status='out_of_memory',error=str(exc))]
            print('PROFILE',json.dumps(result),flush=True)
            reports.append(result)
            gc.collect()
            torch.cuda.empty_cache()
        return reports
    return measure(worlds,steps,trace)


@gpu_job(900)
def bc(samples: bytes,updates: int=200,seed: int=4217):
    setup()
    from coforobo.expert.v5_train import clone
    return clone(samples,updates,seed,root,volume.commit)


@gpu_job(3600)
def ppo(checkpoint: str,worlds: int=WORLDS,steps: int=90,updates: int=10,seed: int=4217,budget_s: int=300):
    import time
    if not 1<=budget_s<=1800:
        raise ValueError('Expected a training budget of 1..1800 seconds')
    deadline = time.monotonic()+budget_s
    setup()
    from coforobo.expert.v5_train import run
    volume.reload()
    check_training_worlds(worlds)
    return run('ppo',worlds,steps,updates,seed,root,checkpoint,volume.commit,deadline=deadline)


@gpu_job(900)
def evaluate(checkpoint: str,worlds: int=WORLDS,steps: int=90,seed: int=6319):
    setup()
    from coforobo.expert.v5_train import run
    volume.reload()
    check_training_worlds(worlds)
    return run('evaluate',worlds,steps,1,seed,root,checkpoint)


@gpu_job(3600)
def pilot(samples: bytes,budget_s: int=300):
    """Soft budget including startup. Modal timeout is only a runaway-job guard."""
    import time

    if not 1<=budget_s<=1800:
        raise ValueError('Expected a pilot budget of 1..1800 seconds')
    started = time.monotonic()
    deadline = started+budget_s
    setup()
    from coforobo.expert.v5_train import clone, run
    warm = clone(samples,200,4217,root,volume.commit)
    print('BC',warm,flush=True)
    if time.monotonic()>=deadline:
        return dict(bc=warm,stop_reason='time_budget_after_bc',seconds=time.monotonic()-started)
    before = run('evaluate',WORLDS,30,1,6319,root,warm['checkpoint'])
    print('BEFORE',before,flush=True)
    # Reserve one deterministic evaluation and a fresh reset. Never cancel a
    # running rollout, optimizer update, or volume commit to meet the target.
    estimate = before['results'][0]['iteration_s']
    train_until = deadline-max(15,1.5*estimate+5)
    if time.monotonic()+1.5*estimate+5>=train_until:
        return dict(bc=warm,before=before,stop_reason='time_budget_before_ppo',seconds=time.monotonic()-started)
    train = run('ppo',WORLDS,30,100,4217,root,warm['checkpoint'],volume.commit,deadline=train_until)
    after = run('evaluate',WORLDS,30,1,6319,root,train['results'][-1]['checkpoint'])
    if before['results'][0]['initial_gap_m']!=after['results'][0]['initial_gap_m']:
        raise RuntimeError('Evaluation starts differ')
    return dict(bc=warm,before=before,train=train,after=after,seconds=time.monotonic()-started)


@gpu_job(3600)
def cycle(banks: list[bytes],budget_s: int=2400,checkpoint: str=''):
    """Free H2, all skills, no fixed-pelvis pilot fallback or dataset publishing."""
    import re
    import time
    start = time.monotonic()
    if not 1<=budget_s<=2400 or not banks or sum(map(len,banks))>64*1024**2:
        raise ValueError('Invalid cycle job')
    if checkpoint and not re.fullmatch(r'[0-9a-f]{32}/update-[0-9]{5}\.pt',checkpoint):
        raise ValueError('Expected <run>/update-NNNNN.pt')
    setup()
    from coforobo.expert.cycle_train import train
    volume.reload()
    folder = root/'cycle'
    result = train(banks[0],folder,volume.commit,worlds=WORLDS,seconds=max(1,budget_s-int(time.monotonic()-start)),
                   resume=folder/checkpoint if checkpoint else None,qualify=True,additional=banks[1:])
    return result


@gpu_job(3600)
def starts(ids: list[int]):
    """Audited scripted integrations -> reset banks with motor-aligned BC targets.

    Writes /runs/banks/starts/<seed>.npz (original) and /runs/banks/aligned/<seed>.npz.
    A seed whose scripted prefix fails the physical audit yields no bank.
    """
    import shutil
    import tempfile
    setup()
    from experiments.probes.cycle_labels import prepare
    from experiments.probes.v5_starts import build
    if not ids or any(not 0<=i<1000 for i in ids) or 86 in ids:
        raise ValueError('Expected train scene ids (never the reserved audit scene 86)')
    tmp = Path(tempfile.mkdtemp())/'starts'
    try:
        build(tmp,ids)
    except RuntimeError as exc:
        if 'No valid curriculum bank' not in str(exc):
            raise
    volume.reload()
    raw,aligned = root/'banks'/'starts',root/'banks'/'aligned'
    raw.mkdir(parents=True,exist_ok=True)
    aligned.mkdir(parents=True,exist_ok=True)
    made = []
    for path in sorted(tmp.glob('*.npz')):
        if (raw/path.name).exists():
            continue
        shutil.copy(path,raw/path.name)
        prepare(path,aligned/path.name)
        made.append(path.stem)
    volume.commit()
    return dict(requested=[17980000+i for i in ids],banks=made)


@app.function(image=image,gpu='L4',cpu=2,memory=16384,volumes={'/warp-cache':kernels,'/runs':volume},
              retries=0,max_containers=2,scaledown_window=10,timeout=7200)
def cycle2(mode: str='bc',budget_s: int=3600,label: str='',overrides: str='{}'):
    """Teacher v5 v2 (coforobo.expert.cycle_ppo). Banks are read from /runs/banks/aligned.

    mode: 'bc' (BC warm start + annealed imitation) or 'scratch' (no BC, same curriculum).
    The soft budget includes setup, both evaluations and the held-out audit.
    """
    import dataclasses
    import time
    start = time.monotonic()
    if mode not in ('bc','scratch','probe') or not 300<=budget_s<=6000:
        raise ValueError('Invalid cycle2 job')
    # FIXES (and the bank provenance check) depend on this flag at import time.
    os.environ['COFOROBO_CCD_PACKED'] = '1'
    setup()
    from coforobo.expert.cycle_ppo import Config, probe, train
    volume.reload()
    # Motor-aligned banks (cycle_labels): BC targets after wrist correction.
    paths = sorted((root/'banks'/'aligned').glob('*.npz'))
    # Domain scene first (the bank whose states seed RL), the rest supply BC rows.
    paths.sort(key=lambda p: (p.stem!='17980019',p.stem))
    banks = [p.read_bytes() for p in paths]
    cfg = dataclasses.replace(Config(bc=mode=='bc'),**json.loads(overrides))
    print('BANKS',[p.stem for p in paths],'CONFIG',dataclasses.asdict(cfg),flush=True)
    if mode=='probe':
        result = probe(banks,cfg,modes=tuple(label.split(',')) if label else ('hold','replay','policy'))
        volume.commit()
        return result
    return train(banks,root/'cycle2',volume.commit,cfg,seconds=max(60,budget_s-int(time.monotonic()-start)),
                 label=label or mode)


@app.local_entrypoint()
def main(action: str='help',worlds: int=WORLDS,steps: int=90,updates: int=10,checkpoint: str='',samples: str='',
         trace: bool=False,large: bool=False,budget_s: int=300,mode: str='bc',label: str='',overrides: str='{}'):
    if action in ('ppo','evaluate','cycle'):
        check_training_worlds(worlds)
    if action=='help':
        print('Use cycle --samples BANK --budget-s 2400 for free H2. Other actions are fixed-base reach only.')
        return
    if action=='cycle2':
        result = cycle2.remote(mode,budget_s,label,overrides)
    elif action=='starts':
        result = starts.remote([int(i) for i in samples.split(',')])
    elif action=='cycle' and samples:
        paths = [Path(p) for p in samples.split(',')]
        result = cycle.remote([p.read_bytes() for p in paths],budget_s,checkpoint)
    elif action=='benchmark':
        result = benchmark.remote(worlds,steps)
    elif action=='profile':
        result = profile.remote(worlds,steps,trace,large)
    elif action=='pilot' and samples:
        result = pilot.remote(Path(samples).read_bytes(),budget_s)
    elif action=='bc' and samples:
        result = bc.remote(Path(samples).read_bytes(),updates)
    elif action=='ppo' and checkpoint:
        result = ppo.remote(checkpoint,worlds,steps,updates,budget_s=budget_s)
    elif action=='evaluate' and checkpoint:
        result = evaluate.remote(checkpoint,worlds,steps)
    else:
        raise ValueError('Expected benchmark, bc --samples, ppo/evaluate --checkpoint')
    print(json.dumps(result,indent=2))
