"""Export bare full-cycle episodes as causal student RGB-D observations.

Student schema version bare-student-rgbd-1:
- Per decision: 10 causal 100 Hz packets of 221 proprioceptive and tactile values.
- 10 future targets in actuator order, flattened to 450 values; no 1 kHz sidecar.
- 10 Hz rectified stereo fisheye RGB (AV1 CRF 30, 608x448) from h2-rgbd-1.
- 10 Hz simulator optical Z in millimetres (uint16, 0 = no hit, 448x608).
  Explicit disparity baselines are tagged separately.
- Teacher-only fields from world.npz/packets.npz (qpos, qvel, fields, ctrl,
  nominal, forces, dose, observer estimates, speed, weights, ...) are excluded.

The exporter renders from the recorded world qpos/fields/dose and never runs
physics. Simulator depth is an AV1 observation for training, not a live sensor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from coforobo.dataset import CHANNELS, distort
from coforobo.env.bare import BareStation
from coforobo.perception import stereo_rgbd as s
from coforobo.rendering import particle_frames
from experiments.probes.stereo_inference import consistent_disparity, depth_batches

SCHEMA = 'bare-student-rgbd-1'
FRAME_STRIDE = 100
JPEG_QUALITY = 96
DEPTH_UNIT_MM = 1.0
HISTORY_STEPS = 10
HISTORY_DT = 10
AHEAD_STEPS = 30
AHEAD_DT = 20

TEACHER_ONLY = [
    'qpos', 'qvel', 'fields', 'ctrl', 'nominal', 'unscored_nominal', 'force_vectors',
    'tool_forces', 'grip_n', 'mat_n', 'base_n', 'handle_mat_n', 'park_n', 'right_n',
    'palm_n', 'tamp_n', 'patch_n', 'shear_n', 'fork_pads_n', 'basket_xyz', 'travel',
    'fork_n', 'pad_n', 'dose', 'steady', 'end_qpos', 'end_qvel', 'spill',
    'final_surface', 'estimate_N', 'extra_mm', 'relief_mm', 'speed', 'enabled',
    'weights', 'base', 'wrench', 'command',
]


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _digest(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _encode_rgb(rgb: np.ndarray) -> bytes:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f'Expected uint8 RGB frame, got {rgb.shape} {rgb.dtype}')
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        '.jpg', bgr,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY,
         cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return encoded.tobytes()


def decode_rgb(encoded: np.ndarray | bytes) -> np.ndarray:
    buf = np.frombuffer(encoded, np.uint8) if isinstance(encoded, bytes) else encoded
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Bad JPEG frame')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def telemetry(episode: Path) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Load 1 kHz packets, apply the recorded student sensor model, return channels."""
    info = json.loads((episode / 'result.json').read_text())
    domain = info['domain']
    with np.load(episode / 'packets.npz') as data:
        missing = [k for k in (*CHANNELS, 'desired') if k not in data.files]
        if missing:
            raise ValueError(f'Missing packet arrays: {missing}')
        values = {k: data[k].astype('f') for k in CHANNELS}
        desired = data['desired'].astype('f')
    n = len(desired)
    if n == 0 or desired.shape != (n, 45):
        raise ValueError(f'Bad desired shape {desired.shape}')
    for k, v in values.items():
        if v.shape[0] != n or not np.isfinite(v).all():
            raise ValueError(f'Bad packet channel {k}: shape {v.shape}')
    rng = np.random.default_rng([int(info['seed']), 312])
    distort(values, float(domain['noise']), rng)
    if not np.isfinite(desired).all():
        raise ValueError('Non-finite desired targets')
    return values, desired, dict(
        seed=int(info['seed']), domain=domain, info=info,
        lag=int(domain['lag_ms']), rgb_lag=int(domain['rgb_lag_ms']),
        noise=float(domain['noise']))


def _las2_depth(las2_run: Callable[[np.ndarray, np.ndarray], np.ndarray],
                left: np.ndarray, right: np.ndarray, geometry: s.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen LAS2-H both ways, apply LR consistency, return full-width dense/masked."""
    dl = np.asarray(las2_run(left, right), dtype=np.float32)
    dr = np.asarray(las2_run(right[:, ::-1].copy(), left[:, ::-1].copy()), dtype=np.float32)[:, ::-1]
    if dl.shape != left.shape[:2] or dr.shape != dl.shape:
        raise ValueError(f'LAS2 disparity shape {dl.shape} does not match {left.shape[:2]}')
    w = dl.shape[1]
    xs = np.arange(w)[None, :] - np.rint(np.maximum(dl, 0)).astype(int)
    back = np.take_along_axis(dr, xs.clip(0, w - 1), axis=1)
    valid = (dl > 0) & (xs >= 0) & (np.abs(dl - back) <= 1.)
    return np.where(valid, dl, 0.).astype(np.float32), valid


def _las2_depth_batch(las2_run: Callable[[np.ndarray, np.ndarray], np.ndarray],
                      left: np.ndarray, right: np.ndarray,
                      geometry: s.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Batched LAS2-H both directions with left-right consistency mask."""
    return consistent_disparity(las2_run, left, right)


@contextmanager
def stereo_batches(model, geometry, frame, count: int, workers: int, batch_size: int):
    """Keep EGL creation, rendering and teardown on the same thread per camera.

    Share the read-only trajectory, not mutable MuJoCo models. Submit only two
    batches ahead so a slow GPU cannot cause an episode-sized RGB allocation.
    """
    if min(count, workers, batch_size) < 1:
        raise ValueError('Expected positive frame count, worker count and batch size')
    with ExitStack() as stack:
        lanes = []
        for _ in range(min(count, workers)):
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            eye = pool.submit(s.Eyes, copy(model), geometry)
            lanes.append((pool, eye))

            def close(pool=pool, eye=eye):
                if eye.exception() is None:
                    pool.submit(eye.result().close).result()
            stack.callback(close)

        pending = deque()
        indices = iter(range(count))

        def submit():
            for _ in range(batch_size):
                i = next(indices, None)
                if i is None:
                    break
                pool, eye = lanes[i % len(lanes)]
                pending.append(pool.submit(lambda eye=eye, i=i: frame(eye.result(), i)))

        def batches():
            while pending:
                pairs = np.stack([pending.popleft().result() for _ in range(min(batch_size, len(pending)))])
                submit()
                yield pairs[:, 0], pairs[:, 1]

        submit()
        submit()
        yield batches()


def export_episode(episode: Path, dest: Path,
                   las2_run: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                   *, frame_limit: int | None = None, shared: bool = False,
                   progress: bool = True, render_workers: int = 1, batch_size: int = 1,
                   depth_source: str | None = None) -> dict[str, Any]:
    """Export an RGB-D LeRobot v2.1 dataset and source receipt."""
    episode, dest = Path(episode), Path(dest)
    if depth_source is None:
        depth_source = 'simulator' if las2_run is None else 'las2-h'
    if (depth_source=='simulator') != (las2_run is None) or (shared and las2_run is None):
        raise ValueError('Do not mix ground truth and disparity estimation')
    if dest.exists():
        raise FileExistsError(dest)
    info = json.loads((episode/'result.json').read_text())
    domain = info['domain']
    prepared = info.get('capture')
    if prepared:
        if las2_run is not None or frame_limit is not None or prepared['schema']!='coforobo-prepared-v1':
            raise ValueError('Prepared episodes require complete simulator RGB-D export')
        if (_digest(episode/'render.npz')!=prepared['render_sha256']
                or _digest(episode/'rows.parquet')!=prepared['rows_sha256']):
            raise ValueError('Prepared episode checksum mismatch')
        meta = dict(seed=info['seed'],lag=domain['lag_ms'],rgb_lag=domain['rgb_lag_ms'],noise=domain['noise'])
        samples = info['samples']
    else:
        values,desired,meta = telemetry(episode)
        samples = len(desired)
    # Never render an exposure that arrives after the final command.
    ticks = list(range(0,samples-meta['rgb_lag'],FRAME_STRIDE))
    with np.load(episode/('render.npz' if prepared else 'world.npz')) as world:
        qpos,fields,dose = world['qpos'],world['fields'],world['dose']
        clouds = particle_frames(world)
    if len(qpos)!=(len(ticks) if prepared else samples) or len(dose)!=len(qpos) or len(fields)<len(ticks):
        raise ValueError('World/packet length mismatch')
    if frame_limit is not None:
        ticks = ticks[:int(frame_limit)]
    if not ticks:
        raise ValueError('No frames to export')
    g = s.Geometry()
    rgb_chunks: list[bytes | np.ndarray] = []
    depths: list[np.ndarray] = []
    frame_ticks: list[int] = []
    started = time.time()

    def consume(j: int, t: int, left: np.ndarray, right: np.ndarray | None,
                dense: np.ndarray | None = None, valid: np.ndarray | None = None) -> None:
        if left.shape != (g.height, g.match, 3):
            raise ValueError(f'Unexpected stereo shape {left.shape}')
        if dense is None or valid is None:
            assert right is not None and las2_run is not None
            dense, valid = _las2_depth(las2_run, left, right, g)
        left_crop = left[:, g.margin:, :]
        disp = np.where(valid, dense, 0.)[:, g.margin:]
        depth = np.zeros_like(disp, dtype=np.float32)
        ok = valid[:, g.margin:] & (disp > 0)
        depth[ok] = s.FOCAL * s.BASELINE / disp[ok]
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        depth_mm[ok] = np.clip(np.rint(depth[ok] * 1000.), 1, 65535).astype(np.uint16)
        encoded = _encode_rgb(left_crop)
        rgb_chunks.append(encoded)
        depths.append(depth_mm)
        frame_ticks.append(int(t))
        if progress and (j == 0 or (j + 1) % 50 == 0 or j + 1 == len(ticks)):
            print(f'{episode.name}: frame {j + 1}/{len(ticks)} {time.time() - started:.1f}s', flush=True)

    model, _ = BareStation.from_record(domain).build()

    def scene(j):
        t = ticks[j]
        fill = float(dose[j]) if prepared else (float(dose[t-1]) if t else 0.)
        return qpos[j if prepared else t],fields[j],fill,t

    def render(eyes, j):
        rng = np.random.default_rng([int(meta['seed']),4242,ticks[j]])
        return eyes.pair(*scene(j),meta['noise'],rng,None if clouds is None else clouds[j])

    if las2_run is not None:
        with stereo_batches(model, g, render, len(ticks), render_workers, batch_size) as batches:
            if batch_size == 1 and not shared:
                for j, (left, right) in enumerate(batches):
                    consume(j, ticks[j], left[0], right[0])
            else:
                for left, dense, valid in depth_batches(batches, las2_run, shared=shared):
                    for k in range(len(left)):
                        j = len(frame_ticks)
                        consume(j, ticks[j], left[k], None, dense[k], valid[k])

    dest.mkdir(parents=True, exist_ok=False)
    from coforobo.lerobot21 import DEPTH_ENCODING, Writer, checksum
    from coforobo.telemetry import privileged
    if not prepared:
        with np.load(episode/'world.npz') as world:
            labels = privileged(world,domain,len(ticks))
    writer = Writer(dest)
    actuators = [model.actuator(i).name for i in range(model.nu)]
    source = dict(episode=episode.name,seed=meta['seed'],result_sha256=_digest(episode/'result.json'))
    if las2_run is None:
        eyes = s.Eyes(model,g)
        try:
            def exposure(j):
                left,right = render(eyes,j)
                mm = eyes.simulator_depth_mm(*scene(j),None if clouds is None else clouds[j])
                if progress and (j==0 or (j+1)%50==0 or j+1==len(ticks)):
                    print(f'{episode.name}: simulator depth {j+1}/{len(ticks)}',flush=True)
                return np.hstack((left[:,g.margin:],right[:,g.margin:])),mm
            if prepared:
                import pyarrow.parquet as pq
                if prepared['actuators']!=actuators:
                    raise ValueError('Recorded actuator order changed')
                table = pq.read_table(episode/'rows.parquet')
                schema = prepared['features']
                columns = {k:np.asarray(table[k].to_pylist(),dtype=v['dtype']) for k,v in schema.items()}
                writer.add_prepared(columns,schema,samples,meta['lag'],meta['rgb_lag'],source,exposure)
            else:
                writer.add(values,desired,ticks,meta['lag'],meta['rgb_lag'],actuators,render_pair=exposure,
                           depth_source=depth_source,labels=labels,stereo_depth=True,servo=True,source=source)
        finally:
            eyes.close()
    else:
        writer.add(values,desired,rgb_chunks,meta['lag'],meta['rgb_lag'],actuators,depth=np.stack(depths),
                   depth_source=depth_source,labels=labels,servo=True,source=source)
    writer.finish()
    geometry = _clean(g.describe())
    from coforobo.perception.stereo_rgbd import sensor_backend
    from coforobo.rendering import render_backend
    info_out = dict(
        schema=SCHEMA,format='lerobot-v2.1',actuator_order=actuators,renderer=render_backend(),sensor=sensor_backend(),
        depth_source=depth_source,decisions=writer.frames,
        source_physics=info.get('physics',{'engine':'native'}),
        episode=episode.name,
        seed=int(meta['seed']),
        samples=int(samples),
        frames=writer.frames,
        frame_stride=FRAME_STRIDE,
        rgb_lag_ms=int(meta['rgb_lag']),
        lag_ms=int(meta['lag']),
        dt=0.001,
        render_workers=int(render_workers),
        las2_batch_size=int(batch_size) if las2_run is not None else 0,
        rgb_shape=[int(g.height), int(g.width), 3],
        depth_shape=[int(g.height), int(g.width)],
        depth_unit='mm',
        rgb_encoding='av1-yuv420p-g2-crf30',
        depth_encoding=DEPTH_ENCODING,
        depth_has_invalid_zero=True,
        geometry=geometry,
        noise=float(meta['noise']),
        student_channels=list(CHANNELS),
        action_target='desired',
        teacher_only_excluded=list(TEACHER_ONLY),
        source=dict(
            path=episode.name,
            tags=list(info.get('tags', [])),
            params=_clean(info.get('params', {})),
            metrics=_clean(info.get('metrics', {})),
            branch=_clean(info.get('branch', {})),
            samples=int(info.get('samples',samples)),
            result_sha256=_digest(episode / 'result.json'),
        ),
        data_sha256=checksum(dest),
        created_at=time.strftime('%Y-%m-%dT%H:%M:%S'),
        seconds=round(time.time() - started, 2),
    )
    (dest / 'info.json').write_text(json.dumps(info_out, indent=2, ensure_ascii=False) + chr(10))
    return info_out


class StudentEpisode:
    """Causal sample accessor for LeRobot v2.1 or read-only legacy NPZ."""

    def __init__(self, path: Path, episode: int=0) -> None:
        from coforobo.lerobot21 import Recording
        path = Path(path)
        self.recording = None
        if (path/'meta/info.json').exists():
            record = self.recording = Recording(path,episode)
            if not record.has_depth:
                raise ValueError('Expected a depth observation')
            self.path = path
            self.decisions,self.lag,self.rgb_lag = record.decisions,record.lag,record.rgb_lag
            self.frame_tick = self.decisions-self.rgb_lag
            self.depth_mm = record.depth()
            return
        if episode:
            raise IndexError(episode)
        if path.is_dir():
            path = path / 'data.npz'
        self.path = path
        with np.load(path, allow_pickle=False) as data:
            self.desired = data['desired']
            self.channels = np.concatenate(
                [data[k].reshape(len(self.desired), -1) for k in CHANNELS], axis=1)
            self.rgb_jpeg = data['rgb_jpeg']
            self.offset = data['rgb_offset']
            self.depth_mm = data['depth_mm']
            self.frame_tick = data['frame_tick']
            self.lag = int(data['lag'])
            self.rgb_lag = int(data['rgb_lag'])
        if self.lag < 1 or not 1 <= self.rgb_lag < FRAME_STRIDE:
            raise ValueError('Invalid sensor lag')
        if len(self.offset) - 1 != len(self.depth_mm) or len(self.frame_tick) != len(self.depth_mm):
            raise ValueError('Inconsistent frame storage')
        self.decisions = np.arange(self.rgb_lag, len(self.desired), FRAME_STRIDE)
        if len(self.decisions) > len(self.depth_mm):
            self.decisions = self.decisions[:len(self.depth_mm)]

    def __len__(self) -> int:
        return len(self.decisions)

    def frame(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.recording is not None:
            rgb = self.recording.rgb(i)
        else:
            a, b = self.offset[i:i + 2]
            rgb = decode_rgb(self.rgb_jpeg[a:b])
        depth_m = self.depth_mm[i].astype(np.float32) / 1000.
        valid = self.depth_mm[i] > 0
        depth = np.where(valid, depth_m, np.nan).astype(np.float32)
        return rgb, depth, valid

    def sample(self, i: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Return (x, y, valid). x has only student-visible fields and past data."""
        if not 0 <= i < len(self):
            raise IndexError(i)
        t = int(self.decisions[i])
        history = np.maximum(0, t - self.lag - np.arange(HISTORY_STEPS - 1, -1, -1) * HISTORY_DT)
        rgb, depth, valid_depth = self.frame(i)
        if self.recording is not None:
            r = self.recording
            x = dict(rgb=rgb,sensors=r.history[i].copy(),previous=r.state[i,-45:].copy())
            if r.depth_key=='observation.images.depth_mm':
                x.update(depth=depth,depth_valid=valid_depth)
            return x,*r.targets(i)
        x = dict(
            rgb=rgb,
            depth=depth,
            depth_valid=valid_depth,
            sensors=self.channels[history],
            previous=self.desired[t - 1].copy(),
        )
        ahead = t + np.arange(AHEAD_STEPS) * AHEAD_DT
        valid = ahead < len(self.desired)
        y = self.desired[np.minimum(ahead, len(self.desired) - 1)]
        return x, y, valid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--frame-limit', type=int, default=None)
    p.add_argument('--sgbm-debug',action='store_true')
    args = p.parse_args()

    def sgbm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return s.sgbm(a, b, margin=0)[:, :]  # explicit debug baseline only

    print(json.dumps(export_episode(args.episode,args.dest,sgbm if args.sgbm_debug else None,
                                    frame_limit=args.frame_limit,
                                    depth_source='sgbm-debug' if args.sgbm_debug else 'simulator'),indent=2))


if __name__ == '__main__':
    main()
