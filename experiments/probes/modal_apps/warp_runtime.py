"""One versioned mjlab CUDA layer for physics, expert and vision images."""
import os
from pathlib import Path

import modal

kernels = modal.Volume.from_name('coforobo-mjwarp41-kernels',create_if_missing=True)

runtime = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('libegl1','libgl1','libglib2.0-0','libosmesa6')
         .pip_install('torch==2.11.0','torchvision==0.26.0',index_url='https://download.pytorch.org/whl/cu128')
         .pip_install('mjlab==1.6.1','mujoco==3.11.0','mujoco-warp==3.11.0','warp-lang==1.14.0',
                      'av==19.1.0','trimesh==4.12.2','opencv-python-headless==5.1.0.95','pyarrow==26.0.1')
         # Match wbc/pyproject.toml overrides; pip cannot resolve the upstream 3.11 pins.
         .pip_install('mujoco==4.1.0','mujoco-core==4.1.0','mujoco-warp==4.1.0','warp-lang==1.20.1')
         # Removing monolithic 3.11 also removes overlapping 4.x bindings.
         .run_commands('python -m pip install --no-deps --force-reinstall mujoco-core==4.1.0 mujoco==4.1.0 mujoco-studio==4.1.0',
                       'python -c "import mujoco, mujoco_warp; assert mujoco.__version__ == mujoco_warp.__version__ == \'4.1.0\'"')
         .env({'WARP_CACHE_PATH':'/warp-cache','COFOROBO_SIM':'mjlab','COFOROBO_DEVICE':'cuda:0','COFOROBO_ROBOT':'h2',
               'MUJOCO_GL':'egl','PYTHONPATH':'/app:/app/h2/src','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}))


# Optional experimental layer, never modify the shared stock image or host venv.
# Mount only the verified algorithm, not another installation's whole package.
def collision_runtime(runtime, overlay):
    import hashlib

    from coforobo.packed_ccd import PACKED
    from experiments.probes.warp_epa import BASE, CONVEX, FILE, FLAT_HASH, NORMAL_FILES, PATCHES, STOP_HASHES
    digest = hashlib.sha256((Path(overlay)/FILE).read_bytes()).hexdigest()
    if digest==NORMAL_FILES[FILE] or digest in STOP_HASHES.values():
        files = {**NORMAL_FILES,FILE:digest}
        convex = hashlib.sha256((Path(overlay)/CONVEX).read_bytes()).hexdigest()
        if digest==STOP_HASHES['guarded'] and convex==FLAT_HASH:
            files[CONVEX] = FLAT_HASH
        if digest==STOP_HASHES['guarded'] and convex==PACKED['collision_convex']:
            files.update({f'mujoco_warp/_src/{key}.py':value for key,value in PACKED.items()})
            runtime = runtime.env({'COFOROBO_CCD_PACKED':'1'})
    elif digest in {p[2] for p in PATCHES.values()}:
        files = {FILE:digest}
    else:
        raise ValueError(f'Unrecognised EPA overlay: {overlay}')
    commands = []
    for file,expected in files.items():
        kernel = Path(overlay)/file
        if hashlib.sha256(kernel.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Incomplete collision overlay: {kernel}')
        runtime = runtime.add_local_file(kernel,f'/opt/{kernel.name}',copy=True)
        commands.append('python -c "from pathlib import Path; import hashlib,importlib.metadata as md; '
                        f'p=Path(md.distribution(\'mujoco-warp\').locate_file(\'{file}\')); '
                        f'assert md.version(\'mujoco-warp\')==\'4.1.0\'; '
                        f'assert p.name!=\'collision_gjk.py\' or hashlib.sha256(p.read_bytes()).hexdigest()==\'{BASE}\'; '
                        f'src=Path(\'/opt/{kernel.name}\').read_bytes(); '
                        f'assert hashlib.sha256(src).hexdigest()==\'{expected}\'; p.write_bytes(src); '
                        'import py_compile; py_compile.compile(str(p),doraise=True)"')
    return runtime.run_commands(*commands,
        'python -c "from mujoco_warp._src import collision_gjk as gjk; '
        'assert not hasattr(gjk,\'MIN_DIST3\')"')


stock_runtime = runtime
if modal.is_local() and (overlay:=os.environ.get('COFOROBO_EPA_OVERLAY')):
    runtime = collision_runtime(stock_runtime,overlay)


def vision_runtime():
    return (runtime.apt_install('git','wget','ca-certificates','gcc','libc6-dev')
    .pip_install('timm','pillow')
    .run_commands(
        'git clone --depth 1 https://github.com/TomTomTommi/LiteAnyStereo /opt/las',
        'cd /opt/las && mkdir -p checkpoints && wget -q '
        'https://huggingface.co/tomtomtommi/LiteAnyStereoV2/resolve/main/LAS2_H.pth '
        '-O checkpoints/LAS2_H.pth',
    )
    .env({'PYOPENGL_PLATFORM':'egl','MKL_NUM_THREADS':'1'}))
