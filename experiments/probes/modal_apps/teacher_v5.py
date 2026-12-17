"""Bounded L4 jobs for the independent Teacher v5 reach curriculum. No automatic runs."""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from experiments.probes.modal_apps.warp_runtime import collision_runtime, kernels, stock_runtime

NAME = 'coforobo-teacher-v5'
app = modal.App(NAME)
volume = modal.Volume.from_name(NAME,create_if_missing=True)
root = Path('/runs')
image = stock_runtime
if modal.is_local():
    import hashlib

    from coforobo.packed_ccd import PACKED
    from experiments.probes.warp_epa import CONVEX, FILE, FLAT_HASH, STOP_HASHES
    overlay = Path(os.environ.get('COFOROBO_EPA_OVERLAY','out/mjlab/epa/epa_guarded_flat'))
    for file,expected in ((FILE,(STOP_HASHES['guarded'],)),(CONVEX,(FLAT_HASH,PACKED['collision_convex']))):
        if hashlib.sha256((overlay/file).read_bytes()).hexdigest() not in expected:
            raise ValueError('Teacher v5 requires --normals --stop guarded --flat')
    image = collision_runtime(stock_runtime,overlay)
image = (image.env({'PYOPENGL_PLATFORM':'egl','MKL_NUM_THREADS':'1'})
         .add_local_file('experiments/probes/modal_apps/warp_runtime.py','/app/experiments/probes/modal_apps/warp_runtime.py')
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


def gpu_job(timeout: int):
    return app.function(image=image,gpu='L4',cpu=2,memory=12288,volumes={'/warp-cache':kernels,'/runs':volume},
                        retries=0,max_containers=1,scaledown_window=10,timeout=timeout)


@gpu_job(900)
def benchmark(worlds: int=128,steps: int=30):
    setup()
    from coforobo.expert.v5_train import run
    return run('benchmark',worlds,steps,1,4217)


@gpu_job(1200)
def profile(worlds: int=128,steps: int=30,trace: bool=False,large: bool=False):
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
def ppo(checkpoint: str,worlds: int=128,steps: int=90,updates: int=10,seed: int=4217):
    setup()
    from coforobo.expert.v5_train import run
    volume.reload()
    return run('ppo',worlds,steps,updates,seed,root,checkpoint,volume.commit)


@gpu_job(900)
def evaluate(checkpoint: str,worlds: int=128,steps: int=90,seed: int=6319):
    setup()
    from coforobo.expert.v5_train import run
    volume.reload()
    return run('evaluate',worlds,steps,1,seed,root,checkpoint)


@app.local_entrypoint()
def main(action: str='help',worlds: int=128,steps: int=90,updates: int=10,checkpoint: str='',samples: str='',
         trace: bool=False,large: bool=False):
    if action=='help':
        print('Explicitly choose benchmark, profile, bc, ppo or evaluate. Fixed-base reach pilot only.')
        return
    if action=='benchmark':
        result = benchmark.remote(worlds,steps)
    elif action=='profile':
        result = profile.remote(worlds,steps,trace,large)
    elif action=='bc' and samples:
        result = bc.remote(Path(samples).read_bytes(),updates)
    elif action=='ppo' and checkpoint:
        result = ppo.remote(checkpoint,worlds,steps,updates)
    elif action=='evaluate' and checkpoint:
        result = evaluate.remote(checkpoint,worlds,steps)
    else:
        raise ValueError('Expected benchmark, bc --samples, ppo/evaluate --checkpoint')
    print(json.dumps(result,indent=2))
