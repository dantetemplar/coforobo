"""Linux sandbox shared by the legacy calculator and the bare MCP notebook."""
import json
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

import numpy as np

# No host Python imports or simulation objects in the worker. Input is copied, never pickled.
WORKER = '''
import sys, json, math
sys.path.insert(0, '/pkgs')
import numpy as np, cv2
cv2.setNumThreads(1)
rgb = np.load('/input/rgb.npy', allow_pickle=False)
depth = np.load('/input/depth.npy', allow_pickle=False)
valid = np.load('/input/valid.npy', allow_pickle=False)
with open('/input/obs.json') as f:
    obs = json.load(f)
camera = obs['camera']
Ps = np.array(camera['P_mm']) if camera.get('P_mm') else np.zeros((0, 3, 4))
P = Ps[0] if len(Ps) else np.zeros((3, 4))
if camera['view'] == 'collage':
    w, h = camera['tile_wh']
    tiles = {name: rgb[i//2*h:(i//2+1)*h, i%2*w:(i%2+1)*w] for i, name in enumerate(camera['panels'])}
with open('/input/code.py') as f:
    exec(compile(f.read(), 'calculation', 'exec'))
'''


def sandbox(tmp, *, notebook=False):
    if not shutil.which('bwrap') or not shutil.which('prlimit'):
        raise ValueError('Isolated Python unavailable: install bubblewrap and util-linux')
    # Only the runtime, selected numeric libraries and the exported observation are mounted.
    # No host home, project, /proc, API credentials, network or writable scratch volume.
    cmd = ['bwrap', '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent',
           '--new-session', '--cap-drop', 'ALL', '--clearenv', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
           '--setenv', 'OMP_NUM_THREADS', '1', '--dir', '/work', '--chdir', '/work']
    for lib in ('lib', 'lib64'):
        if Path('/usr', lib).is_dir():
            cmd += ['--ro-bind', '/usr/'+lib, '/usr/'+lib, '--symlink', 'usr/'+lib, '/'+lib]
    # /usr/local Python (Modal Debian images) keeps libpython under /usr/local/lib.
    for path in ('/usr/local/lib', '/usr/local/lib64'):
        if Path(path).is_dir():
            cmd += ['--dir', str(Path(path).parent), '--ro-bind', path, path]
    cmd += ['--ro-bind', sys.executable, '/python', '--ro-bind', shutil.which('prlimit'), '/prlimit']
    # uv-managed Python can have its standard library outside of /usr.
    stdlib = Path(sysconfig.get_path('stdlib')).resolve()
    local_python = not stdlib.is_relative_to('/usr') or stdlib.is_relative_to('/usr/local')
    if local_python:
        cmd += ['--ro-bind', str(stdlib.parent), '/runtime/lib', '--setenv', 'LD_LIBRARY_PATH', '/runtime/lib']
        cmd += ['--ro-bind', sys.executable, '/runtime/bin/python']
    pkgs = Path(sysconfig.get_path('platlib'))
    packages = ('numpy', 'numpy.libs', 'scipy', 'scipy.libs', 'cv2', 'opencv_python_headless.libs')
    if notebook:
        packages += ('PIL', 'pillow.libs')
    for name in packages:
        if (pkgs/name).is_dir():
            cmd += ['--ro-bind', str(pkgs/name), '/pkgs/'+name]
    python = '/runtime/bin/python' if local_python else '/python'
    cmd += ['--ro-bind', tmp, '/input', '--remount-ro', '/', '/prlimit', '--nproc=1', '--core=0', '--nofile=64']
    if notebook:
        # A process-wide CPU limit would accumulate across unrelated cells.
        cmd += ['--as=4294967296']
    else:
        cmd += ['--cpu=3', '--as=1073741824', '--fsize=16384']
    return [*cmd, python, '-ISB', '-c']


def calculate(code, obs, rgb, depth=None, valid=None):
    if len(code.encode()) > 12000:
        raise ValueError('Limit: 12000 bytes of Python per call')
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as output:
        data = Path(tmp)
        (data/'code.py').write_text(code)
        (data/'obs.json').write_text(json.dumps(obs, allow_nan=False))
        np.save(data/'rgb.npy', rgb, allow_pickle=False)
        if depth is None or valid is None:
            depth = np.full(rgb.shape[:2], np.nan, dtype='f')
            valid = np.zeros(rgb.shape[:2], dtype=bool)
        np.save(data/'depth.npy', depth, allow_pickle=False)
        np.save(data/'valid.npy', valid, allow_pickle=False)
        cmd = [*sandbox(tmp), WORKER]
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                  timeout=6, env={'PATH': '/usr/bin:/bin'})
        except subprocess.TimeoutExpired as exc:
            raise ValueError('Calculation exceeded 6 s') from exc
        output.seek(0)
        text = output.read(4096).decode(errors='replace')
        if output.read(1):
            text += '\n[truncated]'
        if proc.returncode:
            raise ValueError(f'Isolated Python exited {proc.returncode}: {text}')
        return text
