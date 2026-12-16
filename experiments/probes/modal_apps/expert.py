"""Bounded CPU pilot and residual PPO. Run from repository root with modal run."""
from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App('coforobo-hybrid-expert')
REFS = ('turn0', 'turn2_official', 'turn3_official')
image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('libgl1', 'libglib2.0-0')
         .pip_install('numpy==2.5.5', 'scipy==1.18.1', 'mujoco==4.1.0', 'trimesh==4.12.2',
                      'opencv-python-headless', 'pillow')
         .pip_install('torch==2.12.1', index_url='https://download.pytorch.org/whl/cpu')
         .pip_install('av', 'pyarrow')
         .env({'PYTHONPATH': '/app:/app/h2/src', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1'})
         .add_local_dir('coforobo', '/app/coforobo', ignore=['**/__pycache__/**'])
         .add_local_dir('h2/src', '/app/h2/src', ignore=['**/__pycache__/**'])
         .add_local_dir('data/equipment', '/app/data/equipment')
         .add_local_file('out/pickup.xml', '/app/out/pickup.xml'))
for name in REFS:
    image = image.add_local_file(f'out/expert/hybrid/{name}.npz', f'/refs/{name}.npz')


def setup():
    for subdir in ('g1', 'h2'):
        target = Path('/app/data') / subdir
        if not target.exists():
            target.symlink_to(Path('/app/h2/src/coforobo_h2/assets') / subdir, target_is_directory=True)


@app.function(image=image, cpu=1, memory=4096, timeout=150, retries=0)
def pilot() -> dict:
    import time

    import numpy as np

    setup()
    from coforobo.expert.env import ExpertEnv
    start = time.monotonic()
    env = ExpertEnv('/refs/turn0.npz')
    ready = time.monotonic()
    steps = 0
    rows = []
    for tick in (0, 9000, 15000, 30000, 45000, 48000, 54000):
        env.reset(tick, 100)
        while not env.done:
            *_, info = env.step(np.zeros(29))
            steps += info['substeps']
        rows.append(dict(start=tick, stop=env.tick, failure=env.failure))
    elapsed = time.monotonic()-ready
    return dict(physics_steps=steps, seconds=elapsed, setup_s=ready-start, windows=rows,
                seconds_per_million=elapsed*1e6/steps)


@app.function(image=image, cpu=4, memory=12288, timeout=600, retries=0)
def fit(iterations: int) -> dict:
    import subprocess
    import sys
    import tempfile

    setup()
    root = Path(tempfile.mkdtemp())/'run'
    subprocess.run([sys.executable, '-m', 'coforobo.scripts.train_expert', '--ref',
                    '/refs/turn0.npz', '/refs/turn2_official.npz', '--out', str(root),
                    '--envs', '4', '--iterations', str(iterations), '--rollout', '96',
                    '--minibatch', '192', '--epochs', '3', '--lr', '0.00004', '--seed', '18',
                    '--min-horizon', '48', '--max-horizon', '120', '--push-prob', '0.5',
                    '--push-strength', '1', '--action-scale', '0.0005', '--save-every', str(iterations)],
                   check=True, timeout=550)
    return {f.name: f.read_bytes() for f in root.iterdir()}


@app.function(image=image, cpu=1, memory=5120, timeout=240, retries=0, max_containers=8)
def score(name: str, weights: bytes | None, push: bool) -> dict:
    import tempfile

    setup()
    from coforobo.scripts.eval_expert import evaluate
    ckpt = None
    if weights:
        ckpt = Path(tempfile.mkdtemp())/'policy.pt'
        ckpt.write_bytes(weights)
    return evaluate(Path('/refs')/(name+'.npz'), ckpt, push_at=45000 if push else None)


@app.local_entrypoint()
def main(out: str, iterations: int = 0, pilot_path: str = '', checkpoint: str = ''):
    dest = Path(out)
    if not 0 <= iterations <= 80 or (checkpoint and iterations):
        raise ValueError('Choose a checkpoint or up to 80 PPO updates')
    if not iterations and not checkpoint:
        dest.mkdir(parents=True, exist_ok=False)
        report = pilot.remote()
        print(report)
        (dest/'pilot.json').write_text(json.dumps(report, indent=2))
        return
    # Public Modal list rates (USD per physical core-s and GiB-s). Estimate,
    # not a billing receipt. Include 12 validation rollouts and setup overhead.
    speed = json.loads(Path(pilot_path).read_text())['seconds_per_million']
    estimate = (iterations*4*96*20+12*60000)*speed/1e6*(.0000131+5*.00000222)
    print('estimated compute USD', estimate, flush=True)
    if not 0 < estimate < 1.:
        raise ValueError('Outside the pilot budget')
    dest.mkdir(parents=True, exist_ok=False)
    baselines = [score.spawn(name, None, push) for push in (False, True) for name in REFS]
    if iterations:
        for name, blob in fit.remote(iterations).items():
            (dest/name).write_bytes(blob)
        checkpoint = str(dest/f'checkpoint_{iterations:04d}.pt')
    weights = Path(checkpoint).read_bytes()
    policies = [score.spawn(name, weights, push) for push in (False, True) for name in REFS]
    for i, call in enumerate(baselines+policies):
        result = call.get()
        if result['mode'] == 'ppo':
            result['checkpoint'] = checkpoint
        (dest/f'eval_{i:02d}.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result['reference'], result['mode'], result['pushes'], result['tick'],
              result['completed'], result['failure'], flush=True)
