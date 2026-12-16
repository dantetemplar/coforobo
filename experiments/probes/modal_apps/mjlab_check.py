"""Bounded mjlab CUDA parity check. Isolated from the legacy MuJoCo 4.1 images."""
import json
from pathlib import Path

import modal

app = modal.App('coforobo-mjlab-physics')
kernels = modal.Volume.from_name('coforobo-mjwarp41-kernels',create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('libegl1','libgl1','libglib2.0-0','libosmesa6')
         .pip_install('torch==2.11.0','torchvision==0.26.0',index_url='https://download.pytorch.org/whl/cu128')
         .pip_install('mjlab==1.6.1','mujoco==3.11.0','mujoco-warp==3.11.0','warp-lang==1.14.0',
                      'av==19.1.0','trimesh==4.12.2','opencv-python-headless==5.1.0.95','pyarrow==26.0.1')
         # Keep the mjlab dependency override in this disposable image only.
         .pip_install('mujoco==4.1.0','mujoco-core==4.1.0','mujoco-warp==4.1.0','warp-lang==1.20.1')
         # Removing monolithic 3.11 also removes overlapping 4.x bindings.
         .run_commands('python -m pip install --no-deps --force-reinstall mujoco-core==4.1.0 mujoco==4.1.0 mujoco-studio==4.1.0',
                       'python -c "import mujoco, mujoco_warp; assert mujoco.__version__ == mujoco_warp.__version__ == \'4.1.0\'"')
         .env({'WARP_CACHE_PATH':'/warp-cache','COFOROBO_ROBOT':'h2','COFOROBO_SIM':'mjlab','COFOROBO_DEVICE':'cuda:0',
               'MUJOCO_GL':'egl','PYTHONPATH':'/app:/app/h2/src','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
         .add_local_dir('coforobo','/app/coforobo',ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src','/app/h2/src',ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment','/app/data/equipment')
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
def windows(files,deterministic,suite,pad_radius,capsules):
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
            row = compare_window(dict(archive),pad_radius,capsules=capsules)
        print('Completed',key,row['steps'],row['failure'],flush=True)
        kernels.commit()
        yield key, row


@app.local_entrypoint()
def main(worlds: str='16,32,64,128,256',ticks: int=100,output: str='',action: str='batch',
         deterministic: bool=False,pad_radius: float=0.,case: int=2,capsules: bool=False):
    suffix = '_det' if deterministic else ''
    if action in ('windows','suite'):
        if case not in (0,2,3) or (pad_radius and not .25<=pad_radius<=2.5) or (capsules and not pad_radius):
            raise ValueError('Expected case 2, 3 or 0 (both), and a valid pad radius')
        if pad_radius:
            suffix += f'_cap{pad_radius:g}'
        if capsules:
            suffix += '_capsules'
        if case!=2:
            suffix += f'_turn{case}' if case else '_both'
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
        for name,row in windows.remote_gen(data,deterministic,action=='suite',pad_radius,capsules):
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
