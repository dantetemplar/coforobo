"""Export bare dataset episodes to causal student RGB-D observations on Modal L4.

The exporter reads recorded trajectories from coforobo-bare:/bare_dataset_single_100,
exports simulator optical Z at 10 Hz from the same exposure as the left RGB.
The optional shared LAS2 comparison uses an isolated destination.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from experiments.probes.modal_apps.las2 import load_las2
from experiments.probes.modal_apps.warp_runtime import kernels, runtime, vision_runtime

app = modal.App('coforobo-bare-student')
volume = modal.Volume.from_name('coforobo-bare', create_if_missing=True)
SOURCE = '/data/bare_dataset_single_100/episodes'
OUT_ROOT = '/data/bare_sim_depth_warp41_av1'
LAS_ROOT = '/data/bare_student_warp41_av1'

def assets(base):
    return (
        base.add_local_dir('coforobo', '/app/coforobo', ignore=['**/__pycache__/**'])
        .add_local_dir('h2/src', '/app/h2/src', ignore=['**/__pycache__/**'])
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


image = assets(vision_runtime())
sim_image = assets(runtime)


def setup() -> None:
    os.chdir('/app')
    if os.environ.get('MUJOCO_GL') == 'egl':
        os.environ.setdefault('COFOROBO_SENSOR', 'cuda')
    for subdir in ('g1', 'h2'):
        target = Path('/app/data') / subdir
        if not target.exists():
            target.symlink_to(Path('/app/h2/src/coforobo_h2/assets') / subdir, target_is_directory=True)


@app.function(image=image, cpu=2, memory=4096, timeout=240, retries=0)
def shared_bench():
    """Two independent producers sharing one deployed batching queue."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from experiments.probes.stereo_inference import SHAPE, depth_batches, pack, shared_las2, unpack

    rng = np.random.default_rng(42)
    left = rng.integers(0, 256, (4, *SHAPE), dtype=np.uint8)
    right = np.roll(left, -12, axis=2)
    fn = shared_las2()
    start = time.monotonic()
    ref = unpack(fn.remote(pack(left[0], right[0])))
    first = time.monotonic()-start

    def producer():
        batches = [(left, right)] * 4
        return [d for _, d, _ in depth_batches(batches, fn, shared=True)]

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(producer) for _ in range(2)]
        results = [f.result() for f in calls]
    elapsed = time.monotonic()-start
    return dict(first_seconds=first, warm_seconds=elapsed, frames=32,
                median_disparity=float(np.median(ref)),
                repeat_max_error=max(float(np.abs(d[0]-ref).max()) for r in results for d in r))


@app.function(image=image, gpu='L4', cpu=2, memory=8192, timeout=300, retries=0)
def pipeline_bench():
    """Compare identical seeded stereo frames without reading or writing any dataset."""
    import hashlib
    import resource
    import time

    import cv2
    import numpy as np
    import torch

    setup()
    from coforobo.env.bare import BareStation
    from coforobo.perception import stereo_rgbd as s
    from experiments.probes.bare_student import _las2_depth_batch, stereo_batches

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = BareStation.draw(17950000)
    model, _ = cfg.build()
    g = s.Geometry()
    las = load_las2('H')

    def render(eyes, i):
        rng = np.random.default_rng([cfg.seed, 4242, i*100])
        return eyes.pair(model.qpos0, np.zeros(812), 0., i*100, cfg.noise, rng)

    def trial(stream, count):
        hashes, maps, inputs = [], [], []
        start = time.monotonic()
        with stereo_batches(model, g, render, count, 1, 4) as batches:
            for left, right in batches if stream else list(batches):
                d, _ = _las2_depth_batch(las, left, right, g)
                hashes.extend(hashlib.sha256(a.tobytes()+b.tobytes()).digest() for a,b in zip(left,right))
                inputs.append((left,right))
                maps.append(d)
        return time.monotonic()-start, hashes, np.concatenate(maps), inputs

    trial(True, 8)
    serial, ref, d0, _ = trial(False, 64)
    repeat, baseline, d2, _ = trial(False, 64)
    streamed, actual, d1, inputs = trial(True, 64)
    # Separate inter-run renderer drift from changes caused by scheduling inference.
    replay = np.concatenate([_las2_depth_batch(las,a,b,g)[0] for a,b in inputs])

    def compare(hashes, maps):
        return dict(rgb_changed_frames=sum(a!=b for a,b in zip(ref,hashes)),
                    disparity_mae=float(np.abs(d0-maps).mean()), mask_diff=float(np.mean((d0>0)!=(maps>0))))

    return dict(frames=64, serial=serial, repeat=repeat, streamed=streamed,
                serial_drift=compare(baseline,d2), streamed_drift=compare(actual,d1),
                same_input_identical=bool(np.array_equal(d1,replay)),
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


@app.function(image=image, gpu='L4', cpu=4, memory=16384, timeout=600, volumes={'/data': volume})
def bench(gl: str = 'osmesa', batch: int = 1) -> dict:
    import time
    os.environ['MUJOCO_GL'] = gl
    os.environ['PYOPENGL_PLATFORM'] = gl
    setup()
    import numpy as np

    from coforobo.env.bare import BareStation
    from coforobo.perception import stereo_rgbd as s
    cfg = BareStation.draw(17950000)
    m, _ = cfg.build()
    eyes = s.Eyes(m, s.Geometry())
    q = m.qpos0.copy()
    rng = np.random.default_rng([cfg.seed, 1])
    left = right = None

    def render():
        nonlocal left, right
        left, right = eyes.pair(q, np.zeros(812), 0., 0, cfg.noise, rng)

    render()
    t = time.time()
    for _ in range(5):
        render()
    render_s = (time.time() - t) / 5
    eyes.close()
    run = load_las2('H')
    left_b = np.repeat(left[None], batch, axis=0)
    right_b = np.repeat(right[None], batch, axis=0)
    run(left_b, right_b)
    t = time.time()
    for _ in range(3):
        run(left_b, right_b)
    las_s = (time.time() - t) / 3
    return dict(gl=gl, batch=batch, render_s=render_s, las2_batch_s=las_s,
                las2_per_frame_s=las_s / batch, total_per_frame_s=render_s / 4 + 2 * las_s / batch)


@app.function(image=image, gpu='L4', cpu=4, memory=16384, timeout=600, volumes={'/data': volume})
def smoke() -> dict:
    setup()
    import numpy as np

    from coforobo.env.bare import BareStation
    from coforobo.perception import stereo_rgbd as s

    cfg = BareStation.draw(17950000)
    m, _ = cfg.build()
    eyes = s.Eyes(m, s.Geometry())
    q = m.qpos0.copy()
    left, right = eyes.pair(q, np.zeros(812), 0., 0, cfg.noise, np.random.default_rng([cfg.seed, 1]))
    eyes.close()
    run = load_las2('H')
    d = run(left, right)
    return dict(stereo=list(left.shape), disparity=list(d.shape), finite=bool(np.isfinite(d).all()),
                mean=float(d.mean()), has_static=Path('/data/bare_dataset_single_100/episodes').exists())


def cached_episode(dest: Path, depth_source: str='simulator'):
    if not (dest / 'meta/info.json').is_file() or not (dest / 'data/chunk-000/episode_000000.parquet').is_file():
        return None
    try:
        info = json.loads((dest / 'info.json').read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    depth_key = 'privileged.depth_mm' if depth_source=='simulator' else 'observation.images.depth_mm'
    if not all((dest/'videos/chunk-000'/key/'episode_000000.mp4').is_file()
               for key in ('observation.images.left',depth_key)):
        return None
    if (info.get('episode') == dest.name and info.get('data_sha256') and info.get('depth_source')==depth_source
            and info.get('depth_encoding')=='h264rgb-lossless-rg16le-bvalid'
            and info.get('format')=='lerobot-v2.1' and info.get('renderer')=='warp' and info.get('sensor')=='cuda'):
        return info
    return None


@app.function(image=sim_image, cpu=0.25, memory=1024, volumes={'/data': volume}, timeout=180)
def inventory(names: list[str], out_root: str, shared: bool=False) -> dict:
    """Resolve cache hits on CPU before scheduling any L4 containers."""
    volume.reload()
    root = Path(out_root) / 'episodes'
    hits = {}
    for name in names:
        info = cached_episode(root / name,'las2-h' if shared else 'simulator')
        if info is not None:
            hits[name] = dict(episode=name, status='cached', frames=info['frames'], seconds=info['seconds'])
        elif not (Path(SOURCE) / name / 'world.npz').is_file():
            raise FileNotFoundError(f'Missing {SOURCE}/{name}/world.npz; check the Modal workspace')
    return hits


@app.function(image=sim_image, gpu='L4', cpu=2, memory=8192, timeout=600, max_containers=2,
              volumes={'/data': volume,'/warp-cache':kernels})
def export_one(name: str, out_root: str = OUT_ROOT) -> dict:
    return _export(name, out_root, False)


@app.function(image=image, gpu='L4', cpu=2, memory=8192, timeout=1200, max_containers=2,
              volumes={'/data': volume,'/warp-cache':kernels})
def export_shared(name: str, out_root: str = LAS_ROOT) -> dict:
    return _export(name, out_root, True)


def _export(name, out_root, shared):
    setup()
    from experiments.probes.bare_student import export_episode
    dest = Path(out_root) / 'episodes' / name
    if dest.exists():
        info = cached_episode(dest,'las2-h' if shared else 'simulator')
        if info is not None:
            return dict(status='cached', episode=name, info=info)
        raise ValueError(f'Incompatible or incomplete cache; refusing to overwrite {dest}')
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    from experiments.probes.stereo_inference import shared_las2
    run = shared_las2() if shared else None
    info = export_episode(Path(SOURCE) / name, dest, run, shared=shared, render_workers=1, batch_size=4)
    volume.commit()
    return dict(status='ok', episode=name, info=info)


@app.local_entrypoint()
def main(action: str = 'smoke', name: str = 'ep0000_s17950000_l0_f0',
         out_root: str = OUT_ROOT, batch: int = 8, limit: int = 0, shared: bool = False,
         summary: str = '') -> None:
    if shared and out_root==OUT_ROOT:
        out_root = LAS_ROOT
    if not shared and out_root==LAS_ROOT:
        raise ValueError('Refusing to mix simulator and stereo-derived depth')
    summary = summary or f'out/contact_rl/{Path(out_root).name}_summary.json'
    if action == 'shared-bench':
        print(json.dumps(shared_bench.remote(), indent=2))
        return
    if action == 'pipeline-bench':
        print(json.dumps(pipeline_bench.remote(), indent=2))
        return
    if action == 'smoke':
        print(json.dumps(smoke.remote(), indent=2))
        return
    if action == 'bench':
        print(json.dumps(bench.remote(name or 'egl', batch), indent=2))
        return
    export = export_shared if shared else export_one
    if action == 'pilot':
        result = export.remote(name, out_root)
        Path(summary).parent.mkdir(parents=True, exist_ok=True)
        Path(summary).write_text(json.dumps(result, indent=2, ensure_ascii=False) + chr(10))
        print(json.dumps({k: v for k, v in result.items() if k != 'info'}, indent=2))
        if 'info' in result:
            print('frames', result['info'].get('frames'), 'samples', result['info'].get('samples'),
                  'seconds', result['info'].get('seconds'))
        return
    rows = [json.loads(line) for line in Path('out/contact_rl/bare_dataset_single_100_meta/manifest.jsonl').read_text().splitlines() if line.strip()]
    names = [row['episode'] for row in rows]
    if limit > 0:
        names = names[:limit]
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if batch < 1:
        raise ValueError('batch must be positive')
    completed = inventory.remote(names, out_root, shared)
    target = Path(summary)
    target.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        # Preserve manifest order even when the fastest episodes finish first.
        results = [completed[n] for n in names if n in completed]
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(done=len(results), total=len(names), results=results),
                                  indent=2, ensure_ascii=False) + chr(10))
        tmp.replace(target)
        return results

    results = checkpoint()
    print('cached', len(results), 'pending', len(names)-len(results), flush=True)
    with ThreadPoolExecutor(max_workers=min(batch, 8)) as pool:
        calls = {pool.submit(export.remote, n, out_root): n for n in names if n not in completed}
        for call in as_completed(calls):
            n = calls[call]
            try:
                res = call.result()
                info = res['info']
                row = dict(episode=n, status=res['status'], frames=info['frames'], seconds=info['seconds'])
            except Exception as exc:
                row = dict(episode=n, status='error', error=repr(exc))
            completed[n] = row
            print(json.dumps(row, ensure_ascii=False), flush=True)
            results = checkpoint()
    print('DONE', len(results), 'errors', sum(1 for r in results if r['status'] == 'error'))
