"""Bounded CUDA parity checks and continuous replay on the shared mjlab runtime."""
import json
from pathlib import Path

import modal

from experiments.probes.modal_apps.warp_runtime import kernels, runtime

app = modal.App('coforobo-mjlab-physics')
image = (runtime
         .env({'WARP_CACHE_PATH':'/warp-cache','COFOROBO_ROBOT':'h2','COFOROBO_SIM':'mjlab','COFOROBO_DEVICE':'cuda:0',
               'MUJOCO_GL':'egl','PYTHONPATH':'/app:/app/h2/src','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
         .add_local_python_source('experiments.probes.modal_apps.warp_runtime')
         .add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment','/app/data/equipment')
         .add_local_file('out/night/wrist_observer_v1.npz','/app/out/night/wrist_observer_v1.npz')
         .add_local_file('out/contact_rl/feedback/fusion.npz','/app/out/contact_rl/feedback/fusion.npz')
         .add_local_file('out/wbc_pickup_h2.xml','/app/out/wbc_pickup_h2.xml')
         .add_local_file('out/pickup.xml','/app/out/pickup.xml'))


@app.function(image=image,gpu='L4',cpu=2,memory=16384,timeout=1200,max_containers=1,
              volumes={'/warp-cache':kernels})
def check(sizes,ticks,deterministic):
    import gc

    import torch

    setup(deterministic)
    from coforobo.scripts.mjlab_check import compare
    for n in sizes:
        gc.collect()
        torch.cuda.empty_cache()
        print('Starting', n, 'worlds',flush=True)
        row = compare(n,ticks,'cuda:0',render=n==sizes[0])
        kernels.commit()
        yield row


def setup(deterministic):
    import os
    os.environ['COFOROBO_WARP_DETERMINISTIC'] = str(int(deterministic))
    os.chdir('/app')
    for name in ('h2','g1'):
        folder = Path('/app/data')/name
        if not folder.exists():
            folder.symlink_to(Path('/app/h2/src/coforobo_h2/assets')/name,target_is_directory=True)


@app.function(image=image,gpu='L4',cpu=2,memory=16384,timeout=1200,max_containers=1,
              volumes={'/warp-cache':kernels})
def windows(files,deterministic,suite,pad_radius,capsules,middle):
    import io

    import numpy as np

    setup(deterministic)
    from coforobo.scripts.mjlab_windows import LENGTH, WINDOWS, compare_window
    if suite:
        from coforobo.scripts.mjlab_check import compare
        # Full deterministic atomics exceed Warp's signed int32 allocation
        # limit at 256 H2 worlds. Use the small batch for the reproducibility gate.
        for n in ((16,) if deterministic else (16,256)):
            row = compare(n,100,'cuda:0')
            kernels.commit()
            yield f'batch{n}',row
    for key, blob in files.items():
        name = key.split('/')[-1]
        with np.load(io.BytesIO(blob)) as archive:
            if int(archive['tick'])!=WINDOWS[name] or len(archive['ctrl'])!=LENGTH:
                raise ValueError(f'Wrong window: {name}')
            row = compare_window(dict(archive),pad_radius,capsules=capsules,middle=middle)
        print('Completed',key,row['steps'],row['failure'],flush=True)
        kernels.commit()
        yield key, row


@app.function(image=image,gpu='L4',cpu=2,memory=16384,timeout=1200,max_containers=1,
              volumes={'/warp-cache':kernels})
def feedback(inputs,deterministic,pad_radius,capsules,preload_mm,middle,dose_only,balance_n,fast_release,live_finish):
    setup(deterministic)
    import io

    import numpy as np

    from coforobo.scripts.mjlab_windows import build_source, run_feedback
    for number,blob in inputs:
        with np.load(io.BytesIO(blob)) as archive:
            info = json.loads(str(archive['info']))
            commands = archive['commands']
        c,goal = build_source(info,pad_radius,False,capsules,middle)
        result = run_feedback(c,goal,commands,number,pad_radius,False,capsules,preload_mm,middle,dose_only,
                              balance_n,not fast_release,live_finish=live_finish)
        kernels.commit()
        yield str(number),result


@app.local_entrypoint()
def main(worlds: str='16,32,64,128,256',ticks: int=100,output: str='',action: str='batch',
         deterministic: bool=False,pad_radius: float=0.,case: int=2,capsules: bool=False,preload_mm: float=0.,
         middle: bool=False,dose_only: bool=False,balance_n: float=6.,fast_release: bool=False,
         live_finish: bool=False):
    if live_finish and (action!='continuous' or dose_only):
        raise ValueError('Live teacher finish requires a full continuous run')
    if fast_release and not preload_mm:
        raise ValueError('Fast release requires preload')
    if dose_only and action!='continuous':
        raise ValueError('Dose probe requires continuous replay')
    if balance_n!=6. and (not preload_mm or not 4.<=balance_n<=6.):
        raise ValueError('Specify preload and a tactile balance setpoint in [4, 6] N')
    if middle and (not pad_radius or action=='batch'):
        raise ValueError('Middle pad requires a radius and a replay')
    if preload_mm and (action!='continuous' or not 0<preload_mm<=.6):
        raise ValueError('Preload is only for continuous replay; bound in (0, 0.6] mm')
    suffix = '_det' if deterministic else ''
    if action in ('windows','suite','continuous'):
        if case not in (0,2,3) or (pad_radius and not .25<=pad_radius<=2.5) or (capsules and not pad_radius):
            raise ValueError('Expected case 2, 3 or 0 (both), and a valid pad radius')
        if pad_radius:
            suffix += f'_cap{pad_radius:g}'
        if capsules:
            suffix += '_capsules'
        if middle:
            suffix += '_middle'
        if preload_mm:
            suffix += f'_preload{preload_mm:g}_balance{balance_n:g}'
            if fast_release:
                suffix += '_fast'
        if case!=2:
            suffix += f'_turn{case}' if case else '_both'
        if action=='continuous':
            import subprocess
            inputs = []
            for number in ((case,) if case else (2,3)):
                blob = subprocess.check_output(['.venv/bin/python','-c',
                    'import sys,json,numpy as np; from coforobo.scripts.mjlab_windows import source; '
                    '_,_,commands,_,_,info = source(int(sys.argv[1]),prefix_only=sys.argv[2]=="1"); '
                    'np.savez_compressed(sys.stdout.buffer,commands=commands,info=json.dumps(info))',
                    str(number),str(int(live_finish))])
                inputs.append((number,blob))
            prefix = 'live' if live_finish else ('dose' if dose_only else 'continuous')
            target = Path(output or f'out/mjlab/{prefix}_mjlab_gpu{suffix}.json')
            target.parent.mkdir(parents=True,exist_ok=True)
            report = {}
            for name,row in feedback.remote_gen(inputs,deterministic,pad_radius,capsules,preload_mm,middle,
                                                dose_only,balance_n,fast_release,live_finish):
                report[name] = row
                target.write_text(json.dumps(report,indent=2,allow_nan=False))
                print(name,row,flush=True)
            if not all((row['dose_complete'] and not row['stop']) if dose_only else row['report']['physical']
                       for row in report.values()):
                raise SystemExit('Continuous physics gate failed; see '+str(target))
            return
        data = {}
        for number in ((case,) if case else (2,3)):
            folder = Path('out/mjlab/windows' if number==2 else 'out/mjlab/windows_turn3')
            paths = sorted(folder.glob('*.npz'))
            if len(paths)!=9:
                raise ValueError(f'Run coforobo.scripts.mjlab_windows --record --case {number} first')
            prefix = '' if case else f'turn{number}/'
            data.update({prefix+path.stem:path.read_bytes() for path in paths})
        report = {}
        target = Path(output or f'out/mjlab/{action}41_gpu{suffix}.json')
        target.parent.mkdir(parents=True,exist_ok=True)
        for name,row in windows.remote_gen(data,deterministic,action=='suite',pad_radius,capsules,middle):
            report[name] = row
            target.write_text(json.dumps(report,indent=2,allow_nan=False))
            print(name,row,flush=True)
        return
    if action!='batch':
        raise ValueError(action)
    output = output or f'out/mjlab/physics41_gpu{suffix}.json'
    sizes = [int(x) for x in worlds.split(',')]
    if len(sizes)>8 or any(n<1 or n>256 for n in sizes) or not 1<=ticks<=1000:
        raise ValueError('Expected 1..8 sizes in 1..256, 1..1000 ticks')
    if deterministic and max(sizes)>16:
        raise ValueError('For full determinism use --worlds 16; 256 exceeds Warp solver scratch limits')
    result = []
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    for row in check.remote_gen(sizes,ticks,deterministic):
        result.append(row)
        Path(output).write_text(json.dumps(result,indent=2,allow_nan=False))
        print(row,flush=True)
