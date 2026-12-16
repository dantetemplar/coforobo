"""Frozen-teacher recovery study. Run from repo root with PYTHONPATH=. modal run ..."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import modal

from experiments.probes.modal_apps.expert import REFS, image, kernels, setup

app = modal.App('coforobo-expert-recovery')
WEIGHTS = Path('out/expert/fit01/checkpoint_0024.pt')
ROOT = Path('out/expert/hybrid')
IMAGE = (image.add_local_file(WEIGHTS, '/policy.pt')
         .add_local_file('experiments/probes/modal_apps/expert.py', '/app/experiments/probes/modal_apps/expert.py'))
BANK = os.getenv('COFO_BANK')
RUN_IMAGE = IMAGE.add_local_file('experiments/eval/expert_recovery.py', '/app/experiments/eval/expert_recovery.py')
if BANK:
    for name in REFS:
        RUN_IMAGE = RUN_IMAGE.add_local_file(Path(BANK)/(name+'.npz'), '/bank/'+name+'.npz')

PLAN = dict(train=REFS[:2], scenes=REFS,
            starts=dict(approach=3200, carry=8900, fork=11600, landing=34800, transfer=43900, press=47600),
            durations=[40, 160], modes=['live', 'base', 'frozen', 'replay'],
            window_ms=1500, settle_ms=200, joint_mrad=5., tool_mm=1., rotation_deg=1.,
            student='proprioceptive kNN BC, 5 ms, eight neighbours',
            teacher='fit01 checkpoint_0024 + eval02 controller')


def digest(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    return {p.name: digest(p) for p in (WEIGHTS, *(ROOT/(n+'.npz') for n in REFS))}


@app.function(image=IMAGE, gpu='L4', cpu=1, memory=8192, timeout=900, retries=0, max_containers=2,
              volumes={'/warp-cache':kernels})
def capture(scene: str, hashes: dict) -> bytes:
    import io

    import numpy as np
    import torch

    setup()
    from coforobo.expert.env import EnvConfig, ExpertEnv
    from coforobo.expert.policy import ExpertPolicy
    torch.set_num_threads(1)
    path = Path('/refs')/(scene+'.npz')
    assert digest(path) == hashes[path.name] and digest(Path('/policy.pt')) == hashes[WEIGHTS.name]
    policy = ExpertPolicy('/policy.pt')
    env = ExpertEnv(path, EnvConfig(**policy.meta['env']))
    env.reset()
    actions = []
    while not env.done:
        action = policy.act(*env.observe())
        actions.append(action)
        env.step(action)
    if not env.report or not env.report['physical']:
        raise RuntimeError(f'{scene}: clean baseline failed: {env.report}')
    w = env.cell.trace
    out = io.BytesIO()
    np.savez_compressed(out, qpos=w['qpos'][::5], qvel=w['qvel'][::5], ctrl=w['ctrl'], actions=actions,
                        audit=json.dumps(env.report), scene=scene, hashes=json.dumps(hashes))
    return out.getvalue()


@app.function(image=RUN_IMAGE, gpu='L4', cpu=1, memory=8192, timeout=900, retries=0, max_containers=2,
              volumes={'/warp-cache':kernels})
def recover(case: tuple, manifest: dict) -> dict:
    setup()
    from experiments.eval.expert_recovery import trial
    scene, stage, duration = case
    ref = Path('/refs')/(scene+'.npz')
    hashes = manifest['hashes']
    if digest(ref) != hashes[ref.name] or digest(Path('/policy.pt')) != hashes[WEIGHTS.name]:
        raise ValueError('Reference or checkpoint changed')
    for n in REFS:
        if digest(Path('/bank')/(n+'.npz')) != manifest['bank'][n]:
            raise ValueError('Clean bank changed')
    return trial(scene, stage, duration, manifest['plan'], ref, Path('/bank'), Path('/policy.pt'))


@app.local_entrypoint()
def main(out: str, pilot: str = 'out/expert/pilot02/pilot.json'):
    root = Path(out)
    hashes = inputs()
    speed = json.loads(Path(pilot).read_text())['seconds_per_million']
    # Upper estimate: one complete clean run per scene, then a prefix and
    # four full continuations for every intervention, including early exits.
    trials = len(REFS)*len(PLAN['starts'])*len(PLAN['durations'])
    steps = 60000 * (len(REFS) + (1+len(PLAN['modes']))*trials)
    estimate = steps*speed/1e6*(.0000131 + 6*.00000222)
    if not 0 < estimate < 1:
        raise ValueError('Outside the pilot budget')
    root.mkdir(exist_ok=False, parents=True)
    manifest = dict(plan=PLAN, hashes=hashes, estimated_compute_usd=estimate)
    if BANK:
        bank = Path(BANK)
        if json.loads((bank/'plan.json').read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError('Study design or inputs differ from capture')
        manifest['bank'] = {name: digest(bank/(name+'.npz')) for name in REFS}
    (root/'plan.json').write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)
    if BANK:
        cases = [(n, stage, duration) for stage in PLAN['starts'] for n in REFS for duration in PLAN['durations']]
        failures = []
        for row in recover.map(cases, kwargs={'manifest': manifest}, order_outputs=False, return_exceptions=True):
            if isinstance(row, Exception):
                failures.append(str(row)[:400])
                print(failures[-1], flush=True)
                continue
            key = f"{row['scene']}_{row['stage']}_{row['duration']}"
            (root/(key+'.json')).write_text(json.dumps(row, indent=2, allow_nan=False))
            print(key, row['student_failure'], {k: v['physical'] for k, v in row['results'].items()}, flush=True)
        if failures:
            raise RuntimeError(f'{len(failures)} invalid trials')
        return
    jobs = {n: capture.spawn(n, hashes) for n in REFS}
    for name, job in jobs.items():
        (root/(name+'.npz')).write_bytes(job.get())
        print('Captured', name, flush=True)
