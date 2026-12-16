"""One versioned mjlab CUDA layer for physics, expert and vision images."""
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
