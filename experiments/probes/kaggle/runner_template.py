# coforobo Kaggle runner. JOB is substituted per kernel; each job may set "gpu" (0 or 1): one worker per GPU.
JOB = __JOB__
import os, sys, subprocess, json, time, glob, shutil, tarfile
from pathlib import Path
t0 = time.time()
def sh(c):
    print('$', c, flush=True)
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    return r.returncode
sh('nvidia-smi -L; python --version')
sh('pip install -q mjlab==1.6.1 trimesh av opencv-python-headless pyarrow greenlet')
sh('pip install -q mujoco==4.1.0 mujoco-core==4.1.0 mujoco-warp==4.1.0 warp-lang==1.20.1')
sh('pip install -q --no-deps --force-reinstall mujoco-core==4.1.0 mujoco==4.1.0 mujoco-studio==4.1.0')
W = Path('/kaggle/working'); APP = W/'app'; APP.mkdir(parents=True, exist_ok=True)
def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    print('found', name, hits, flush=True); return hits[0] if hits else None
for name in ('static.tgz', 'code.tgz'):
    with tarfile.open(find(name)) as t: t.extractall(APP)
if (c := find('warpcache.tgz')):
    with tarfile.open(c) as t: t.extractall(W)
import importlib.metadata as md
src = Path(md.distribution('mujoco-warp').locate_file('mujoco_warp/_src'))
for f in (APP/'overlay/mujoco_warp/_src').glob('*.py'):
    shutil.copy(f, src/f.name)
try:
    Path('/runs').symlink_to(APP/'runs', target_is_directory=True)
except Exception as e:
    print('no /runs symlink', e, flush=True)
for robot in ('g1','h2'):
    p = APP/'data'/robot
    if not p.exists(): p.symlink_to(APP/'h2/src/coforobo_h2/assets'/robot, target_is_directory=True)
OUT = W/'out'; OUT.mkdir(exist_ok=True)
WORKER = r'''
import os, sys, json, time, dataclasses, traceback
from pathlib import Path
jobs = json.loads(Path(sys.argv[1]).read_text()); OUT = Path(sys.argv[2])
os.chdir('/kaggle/working/app'); sys.path[:0] = ['/kaggle/working/app', '/kaggle/working/app/h2/src']
from coforobo.expert.cycle_ppo import Config, probe, train
RUNS = Path('/runs')
paths = sorted((RUNS/'banks'/'aligned').glob('*.npz'))
paths.sort(key=lambda p: (p.stem!='17980019', p.stem))
banks = [p.read_bytes() for p in paths]
t0 = time.time()
for job in jobs:
    cfg = dataclasses.replace(Config(bc=job['mode']=='bc'), **job.get('overrides', {}))
    print('JOB', job.get('name'), json.dumps(job), flush=True)
    try:
        if job['mode']=='probe':
            res = probe(banks, cfg, modes=tuple(job['label'].split(',')), **job.get('kw', {}))
        else:
            res = train(banks, RUNS/'cycle2', lambda: None, cfg, seconds=job['seconds'], label=job['label'])
        (OUT/f"{job['name']}.json").write_text(json.dumps(res, default=str, indent=1))
        print('RESULT', job['name'], json.dumps(res, default=str)[:4000], flush=True)
    except Exception:
        traceback.print_exc()
    print('elapsed', time.time()-t0, flush=True)
'''
(W/'worker.py').write_text(WORKER)
env = dict(os.environ, WARP_CACHE_PATH=str(W/'warp-cache'), COFOROBO_SIM='mjlab', COFOROBO_DEVICE='cuda:0',
           COFOROBO_ROBOT='h2', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', COFOROBO_CCD_PACKED='1', PYTHONPATH=f'{APP}:{APP}/h2/src')
procs = []
for g in sorted({j.get('gpu', 0) for j in JOB}):
    jf = W/f'jobs{g}.json'; jf.write_text(json.dumps([j for j in JOB if j.get('gpu', 0)==g]))
    log = open(OUT/f'worker{g}.log', 'w')
    procs.append((g, log, subprocess.Popen([sys.executable, str(W/'worker.py'), str(jf), str(OUT)], cwd=APP,
                                           env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), stdout=log, stderr=subprocess.STDOUT)))
    time.sleep(20)
for g, log, p in procs:
    p.wait(); log.close()
    print(f'==== worker {g} rc={p.returncode}', flush=True)
    print((OUT/f'worker{g}.log').read_text()[-30000:], flush=True)
for p in Path('/runs/cycle2').glob('**/*'):
    if p.is_file() and p.suffix in ('.json','.jsonl','.pt','.txt','.log') and p.stat().st_size<50e6:
        d = OUT/'runs'/p.relative_to('/runs'); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, d)
for p in (APP/'runs/tracker').glob('*.pt'):
    shutil.copy(p, OUT/p.name)
shutil.rmtree(APP, ignore_errors=True)
shutil.rmtree(W/'warp-cache', ignore_errors=True)
print('total', time.time()-t0)
