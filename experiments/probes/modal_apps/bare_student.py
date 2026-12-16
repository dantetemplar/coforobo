"""Export bare dataset episodes to causal student RGB-D observations on Modal L4.

Discover completed physical trajectories on the shared Volume. Render both RGB
cameras and aligned simulator optical Z; publish one ordered LeRobot v2.1 root.
The optional shared LAS2 comparison uses an isolated destination.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from experiments.probes.modal_apps.las2 import load_las2
from experiments.probes.modal_apps.warp_runtime import kernels, runtime, vision_runtime
from experiments.probes.student_dataset import LAS_ROOT, OUT_ROOT, SOURCE_ROOT, discover, publish, validate

app = modal.App('coforobo-bare-student')
volume = modal.Volume.from_name('coforobo-bare', create_if_missing=True)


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


@app.function(image=sim_image, gpu='L4', cpu=2, memory=8192, timeout=600,
              volumes={'/data': volume,'/warp-cache':kernels}, retries=0)
def smoke() -> dict:
    setup()
    import numpy as np

    from coforobo.env.bare import BareStation
    from coforobo.perception import stereo_rgbd as s

    cfg = BareStation.draw(17950000)
    m, _ = cfg.build()
    eyes = s.Eyes(m, s.Geometry())
    q = m.qpos0.copy()
    height = np.zeros(812)
    try:
        left,right = eyes.pair(q,height,0.,0,cfg.noise,np.random.default_rng([cfg.seed,1]))
        mm = eyes.simulator_depth_mm(q,height,0.,0)
        if left.shape!=right.shape or mm.dtype!=np.uint16 or mm.shape!=(448,608) or not mm.any():
            raise ValueError('Invalid simulated exposure')
        from tempfile import TemporaryDirectory

        from coforobo.episode_video import Encoder
        from coforobo.lerobot21 import DEPTH, FPS, pack_depth
        with TemporaryDirectory() as tmp:
            with Encoder(Path(tmp)/'depth.mp4',(*mm.shape,3),FPS,depth=True) as track:
                track.append(pack_depth(mm))
        return dict(stereo=list(left[:,eyes.g.margin:].shape),depth=list(mm.shape),key=DEPTH,
                    valid=float(np.mean(mm>0)),has_static=(Path(SOURCE_ROOT)/'episodes').exists())
    finally:
        eyes.close()


@app.function(image=sim_image, cpu=0.5, memory=2048, volumes={'/data': volume}, timeout=600)
def inventory(source_root: str, out_root: str, name: str, limit: int, shared: bool):
    """Reject absent inputs and incompatible caches before scheduling L4s."""
    volume.reload()
    rows = discover(Path(source_root),name,limit)
    hits = {}
    for row in rows:
        folder = Path(out_root)/'episodes'/row['episode']
        if folder.exists():
            info,_ = validate(folder,row,shared)
            hits[folder.name] = dict(episode=folder.name,status='cached',frames=info['frames'],seconds=info['seconds'])
    return rows,hits


@app.function(image=sim_image, cpu=2, memory=4096, volumes={'/data': volume}, timeout=3600, max_containers=1)
def assemble(out_root: str, rows: list[dict], shared: bool):
    volume.reload()
    report = publish(Path(out_root),rows,shared)
    volume.commit()
    return report


@app.function(image=sim_image, gpu='L4', cpu=2, memory=8192, timeout=1200, max_containers=2,
              volumes={'/data': volume,'/warp-cache':kernels}, retries=0)
def export_one(row: dict, out_root: str, source_root: str) -> dict:
    return _export(row,out_root,source_root,False)


@app.function(image=image, gpu='L4', cpu=2, memory=8192, timeout=1200, max_containers=2,
              volumes={'/data': volume,'/warp-cache':kernels}, retries=0)
def export_shared(row: dict, out_root: str, source_root: str) -> dict:
    return _export(row,out_root,source_root,True)


def _export(row, out_root, source_root, shared):
    from tempfile import TemporaryDirectory

    import cv2
    import torch

    setup()
    from experiments.probes.bare_student import export_episode
    from experiments.probes.stereo_inference import shared_las2
    volume.reload()
    name = row['episode']
    dest = Path(out_root)/'episodes'/name
    if dest.exists():
        info,_ = validate(dest,row,shared)
        return dict(status='cached',episode=name,info=info)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run = shared_las2() if shared else None
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/name
        export_episode(Path(source_root)/'episodes'/name,stage,run,shared=shared,render_workers=1,batch_size=4)
        info,_ = validate(stage,row,shared)
        stage.rename(dest)
    volume.commit()
    return dict(status='ok',episode=name,info=info)


@app.function(image=sim_image,gpu='L4',cpu=2,memory=8192,timeout=1200,retries=0,max_containers=3,
              volumes={'/data':volume,'/warp-cache':kernels})
def render_coffee(row: dict):
    setup()
    import cv2
    import torch

    from experiments.probes.coffee_release import render
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    volume.reload()
    result = render(Path('/data/coffee300-v1'),Path('/data/coffee300-render'),row)
    volume.commit()
    return result


@app.function(image=sim_image,cpu=2,memory=4096,timeout=3600,retries=0,max_containers=1,volumes={'/data':volume})
def coffee_index(finalize: bool):
    from experiments.probes.coffee_release import release, select
    volume.reload()
    rows = select(Path('/data/coffee300-v1'))
    root = Path('/data/coffee300-render')
    pending = [row for row in rows if not (root/'episodes'/row['episode']/'verified.json').is_file()]
    result = dict(accepted=len(rows),pending=pending)
    if finalize:
        if pending:
            raise ValueError('Unverified shards remain')
        result['dataset'] = release(root,rows)
        volume.commit()
    return result


@app.local_entrypoint()
def main(action: str = 'smoke', name: str = '',
         out_root: str = OUT_ROOT, batch: int = 8, limit: int = 0, shared: bool = False,
         summary: str = '', source_root: str = SOURCE_ROOT) -> None:
    if shared and out_root==OUT_ROOT:
        out_root = LAS_ROOT
    if not shared and out_root==LAS_ROOT:
        raise ValueError('Refusing to mix simulator and stereo-derived depth')
    summary = summary or f'out/contact_rl/{Path(out_root).name}_summary.json'
    if action in ('coffee-render','coffee-index','coffee-release'):
        if shared or limit<0:
            raise ValueError('Expected simulator observations and nonnegative limit')
        report = coffee_index.remote(action=='coffee-release')
        pending = report.pop('pending')
        print(json.dumps(dict(report,pending=len(pending))),flush=True)
        if action=='coffee-render':
            for verified in render_coffee.map(pending[:limit or None],order_outputs=False):
                print('Verified',verified['episode'],verified['frames'],flush=True)
        return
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
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if action not in ('pilot','all','export','inventory','assemble') or batch<1 or limit<0:
        raise ValueError('Expected pilot, all, export, inventory or assemble and a positive batch')
    for value in (source_root,out_root):
        if not Path(value).is_relative_to('/data') or '..' in Path(value).parts:
            raise ValueError('Expected a directory on the /data Volume')
    if Path(source_root)==Path(out_root):
        raise ValueError('Keep physical archives separate from training datasets')
    export = export_shared if shared else export_one
    rows,completed = inventory.remote(source_root,out_root,name if action=='pilot' else '',
                                      1 if action=='pilot' else limit,shared)
    names = [row['episode'] for row in rows]
    if action=='inventory':
        print(json.dumps(dict(total=len(names),cached=len(completed),pending=len(names)-len(completed))))
        return
    if action=='assemble' and len(completed)!=len(rows):
        raise ValueError('Missing episode shards; run --action export')
    if (action=='pilot' or limit) and summary==f'out/contact_rl/{Path(out_root).name}_summary.json':
        summary = f'out/contact_rl/{Path(out_root).name}_partial_summary.json'
    target = Path(summary)
    target.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint(dataset=None):
        # Preserve manifest order even when the fastest episodes finish first.
        results = [completed[n] for n in names if n in completed]
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(done=len(results),total=len(names),results=results,source_root=source_root,
                                       out_root=out_root,manifest=rows,dataset=dataset),
                                  indent=2, ensure_ascii=False) + chr(10))
        tmp.replace(target)
        return results

    results = checkpoint()
    print('cached', len(results), 'pending', len(names)-len(results), flush=True)
    with ThreadPoolExecutor(max_workers=min(batch, 8)) as pool:
        calls = {pool.submit(export.remote,row,out_root,source_root):row['episode']
                 for row in rows if row['episode'] not in completed}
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
    if any(r['status']=='error' for r in results):
        raise RuntimeError(f'Incomplete export; see {target}. Rerun to resume.')
    dataset = assemble.remote(out_root,rows,shared)
    checkpoint(dataset)
    print('Published',json.dumps(dataset),flush=True)
