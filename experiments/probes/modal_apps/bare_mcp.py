"""Bare H2 simulator on Modal: on-demand HTTP MCP server and parallel dataset workers.

Deploy HTTP MCP:
    modal deploy experiments/probes/modal_apps/bare_mcp.py

Run a bounded dataset wave from local:
    .venv/bin/python -m experiments.probes.bare_candidates ...  # optional local spec
    modal run experiments/probes/modal_apps/bare_mcp.py::batch --start-cid 0 --target 100

The MCP endpoint is https://<app>--serve.modal.run/mcp (printed by modal deploy).
Each serve container holds one BareLab session; tokens/episodes are stored in the
coforobo-bare Volume under /data/live. Batch workers write full episodes under
/data/bare_dataset_100/episodes on the same volume.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

app = modal.App('coforobo-bare')
volume = modal.Volume.from_name('coforobo-bare', create_if_missing=True)
DATASET_DIR = '/data/bare_dataset_100'

base = (
    modal.Image.debian_slim(python_version='3.12')
    .apt_install('libgl1', 'libglib2.0-0', 'libosmesa6', 'bubblewrap', 'util-linux')
    .pip_install(
        'numpy==2.5.5', 'scipy==1.18.1', 'mujoco==4.1.0', 'trimesh==4.12.2',
        'opencv-python-headless', 'pillow', 'mcp>=1.20,<2', 'av', 'pyarrow',
    )
    .env({
        'PYTHONPATH': '/app:/app/h2/src',
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa',
        'COFOROBO_ROBOT': 'h2', 'COFOROBO_SIM': 'native',  # archived CPU teacher and exact replay
    })
    .add_local_dir('coforobo', '/app/coforobo', ignore=['**/__pycache__/**'])
    .add_local_dir('h2/src', '/app/h2/src', ignore=['**/__pycache__/**'])
    .add_local_dir('mcp_flow', '/app/mcp_flow', ignore=['**/__pycache__/**'])
    .add_local_dir('experiments', '/app/experiments', ignore=['**/__pycache__/**'])
    .add_local_dir('data/equipment', '/app/data/equipment')
    .add_local_file('out/pickup.xml', '/app/out/pickup.xml')
    .add_local_file('out/wbc_holder.xml', '/app/out/wbc_holder.xml')
    .add_local_file('out/wbc_pickup_h2.xml', '/app/out/wbc_pickup_h2.xml')
    .add_local_file('out/wbc_station.xml', '/app/out/wbc_station.xml')
    .add_local_file('out/cycle/scene.xml', '/app/out/cycle/scene.xml')
    .add_local_file('out/cycle/grind.xml', '/app/out/cycle/grind.xml')
    .add_local_file('out/cycle/carry.npz', '/app/out/cycle/carry.npz')
    .add_local_file('out/contact_rl/feedback/fusion.npz', '/app/out/contact_rl/feedback/fusion.npz')
    .add_local_file('out/night/wrist_observer_v1.npz', '/app/out/night/wrist_observer_v1.npz')
    .add_local_file('out/pickup/pickup_bc.npz', '/app/out/pickup/pickup_bc.npz')
    .add_local_file('out/contact_rl/profiles_01/selected/left/policy.npz',
                    '/app/out/contact_rl/profiles_01/selected/left/policy.npz')
    .add_local_file('out/contact_rl/profiles_01/selected/right/policy.npz',
                    '/app/out/contact_rl/profiles_01/selected/right/policy.npz')
)


def setup():
    os.chdir('/app')
    for subdir in ('g1', 'h2'):
        target = Path('/app/data') / subdir
        if not target.exists():
            target.symlink_to(Path('/app/h2/src/coforobo_h2/assets') / subdir, target_is_directory=True)


@app.function(image=base, cpu=1, memory=6144, timeout=1200, retries=0, max_containers=40,
              volumes={'/data': volume})
def run_cid(cid: int, seed_start: int) -> dict:
    setup()
    from experiments.probes.bare_dataset_stream import make_cluster, run_cluster
    task = make_cluster(cid, seed_start, Path(DATASET_DIR) / 'episodes')
    Path(DATASET_DIR, 'episodes').mkdir(parents=True, exist_ok=True)
    result = run_cluster(task)
    volume.commit()
    return result


@app.function(image=base, cpu=1, memory=4096, timeout=120, volumes={'/data': volume})
def debug_server() -> dict:
    setup()
    import socket
    import subprocess
    import sys
    import time
    p = subprocess.Popen(
        [sys.executable, '-m', 'mcp_flow.bare', '/tmp/debug_world', '17876031', '--serve',
         '--transport', 'http', '--host', '127.0.0.1', '--port', '8765'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
    time.sleep(8)
    polled = p.poll()
    try:
        sock = socket.create_connection(('127.0.0.1', 8765), 3)
        sock.close()
        connected = True
    except Exception as exc:
        connected = repr(exc)
    if p.poll() is None:
        p.terminate()
    try:
        out, _ = p.communicate(timeout=5)
    except Exception:
        p.kill()
        out, _ = p.communicate()
    result = dict(polled=polled, connected=connected, output=out[-8000:])
    Path('/data/debug.json').write_text(json.dumps(result, indent=2))
    volume.commit()
    return result


@app.function(image=base, cpu=2, memory=8192, timeout=3600, max_containers=1,
              volumes={'/data': volume})
@modal.asgi_app()
def serve():
    setup()
    import time

    from mcp_flow.bare import BareLab, build_server
    cfg = Path('/data/live/config.json')
    config = json.loads(cfg.read_text()) if cfg.exists() else {}
    seed = int(config.get('seed', os.getenv('BARE_SEED', '17876031')))
    folder = Path(config.get('folder') or f'/data/live/seed_{seed}_{int(time.time())}')
    folder.mkdir(parents=True, exist_ok=True)
    lab = BareLab(folder, seed)
    inner = build_server(lab, stateless_http=True, disable_dns_rebinding=True).streamable_http_app()

    async def app(scope, receive, send):
        # Modal buffers streaming GET headers; MCP clients tolerate 405 for the optional notification stream.
        if scope['type'] == 'http' and scope['method'] == 'GET':
            await send({'type': 'http.response.start', 'status': 405,
                        'headers': [(b'content-length', b'0')]})
            await send({'type': 'http.response.body', 'body': b''})
            return
        await inner(scope, receive, send)

    return app


@app.function(image=base, cpu=1, memory=4096, timeout=300, volumes={'/data': volume})
def compute_smoke() -> dict:
    setup()
    import tempfile

    from mcp_flow.bare import BareLab
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        lab = BareLab(Path(tmp), 17876031)
        try:
            reset = lab.call('reset', dict(state='start'))
            result['reset_error'] = reset.isError
            state = reset.structuredContent['state']
            reply = lab.call('compute', dict(state=state, code='print(gt["mat"]["top_z_mm"]); show(left)'))
            result.update(compute_error=reply.isError, structured=reply.structuredContent, content_types=[c.type for c in reply.content])
            lab.call('finish', dict(state=state, note='compute smoke'))
        finally:
            lab.close()
    Path('/data/compute_smoke.json').write_text(json.dumps(result, indent=2, default=str))
    volume.commit()
    return result


@app.function(image=base, cpu=1, memory=4096, timeout=180)
def smoke() -> dict:
    setup()
    from experiments.probes.bare_dataset_stream import _setup
    run, cfg, knots, initial = _setup(17891000, {'seed': 17891000})
    return dict(seed=17891000, shape=list(initial.shape), bands=int(cfg.rgb_lag_ms),
                has_bwrap=bool(__import__('shutil').which('bwrap')))


@app.function(image=base, cpu=24, memory=49152, timeout=7200, max_containers=1,
              volumes={'/data': volume})
def run_batch(target: int = 100, max_clusters: int = 80, start_cid: int = 0,
              seed_start: int = 17950000, workers: int = 16,
              dataset_dir: str = '/data/bare_dataset_single_100') -> dict:
    """One Modal container, many worker processes: reuse the instance across clusters."""
    setup()
    import multiprocessing
    import time
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    from experiments.probes.bare_dataset_stream import make_cluster, run_cluster

    root = Path(dataset_dir)
    ep = root / 'episodes'
    ep.mkdir(parents=True, exist_ok=True)
    log_path = root / 'run_log.jsonl'
    state_path = root / 'state.json'
    ok = 0
    for result_file in ep.glob('*/result.json'):
        try:
            if json.loads(result_file.read_text()).get('diagnosis', {}).get('physical'):
                ok += 1
        except Exception:
            pass
    cid = start_cid
    stop = start_cid + max_clusters
    rows = []
    pending = {}
    ctx = multiprocessing.get_context('fork')

    def submit(pool, c):
        task = make_cluster(c, seed_start, ep)
        pending[pool.submit(run_cluster, task)] = task

    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        while len(pending) < workers and cid < stop and ok < target:
            submit(pool, cid)
            cid += 1
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                task = pending.pop(fut)
                try:
                    result = fut.result()
                except Exception as exc:
                    result = {'status': 'crash', 'cid': task['cid'], 'seed': task['seed'], 'error': repr(exc)}
                items = result.get('results', [result])
                new_ok = sum(1 for r in items if r.get('status') == 'ok')
                ok += new_ok
                row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), cid=task['cid'], seed=task['seed'],
                           status=result.get('status'), new_ok=new_ok, total_ok=ok,
                           details=[{k: v for k, v in r.items()
                                     if k in ('status', 'reason', 'error', 'seed', 'landing', 'finish', 'tags')}
                                    for r in items])
                rows.append(row)
                with log_path.open('a') as f:
                    f.write(json.dumps(row, ensure_ascii=False) + chr(10))
                state = dict(total_ok=ok, target=target, next_cid=cid, attempts=len(rows),
                             workers=workers, one_container=True, updated=row['time'])
                state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False))
                volume.commit()
                print(json.dumps(row, ensure_ascii=False)[:600], flush=True)
            while len(pending) < workers and cid < stop and ok < target:
                submit(pool, cid)
                cid += 1
    summary = dict(total_ok=ok, target=target, next_cid=cid, attempts=len(rows),
                   one_container=True, dataset_dir=dataset_dir,
                   workers=workers, rows=rows)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    volume.commit()
    return summary


@app.local_entrypoint()
def batch(start_cid: int = 0, target: int = 100, max_clusters: int = 80,
          seed_start: int = 17950000, workers: int = 16,
          dataset_dir: str = '/data/bare_dataset_single_100',
          out: str = 'out/contact_rl/bare_dataset_100_modal_summary.json') -> None:
    """Run the whole batch in one Modal container with worker processes (reused instance)."""
    summary = run_batch.remote(target=target, max_clusters=max_clusters, start_cid=start_cid,
                               seed_start=seed_start, workers=workers, dataset_dir=dataset_dir)
    dest = Path(out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"DONE ok={summary['total_ok']} target={target} next_cid={summary['next_cid']}", flush=True)
