"""Export audited episodes into a compact, causal imitation dataset; no world labels in samples."""


from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from coforobo.control.dex3 import MAX_N
from coforobo.control.proprio import JOINTS, Packet
from coforobo.env.cell import Domain, restore_domain
from coforobo.rendering import Eyes
from coforobo.util import digest, save

CHANNELS = tuple(Packet.__annotations__)


def distort(values: dict[str, np.ndarray], scale: float, rng: np.random.Generator) -> None:
    """Student-side sensor augmentation, not a change to the teacher servo."""
    for key, sigma in [('q', .0002), ('dq', .005), ('tau', .025), ('touch', .03)]:
        x = values[key]
        x += rng.normal(0., scale*sigma, x.shape).astype('f')
    np.clip(values['touch'], 0., MAX_N, out=values['touch'])
    imu = values['imu']
    imu += rng.standard_normal(imu.shape, dtype=np.float32)*np.array([.0002]*4+[.002]*3+[.05]*3)*scale
    imu[:, :, :4] /= np.linalg.norm(imu[:, :, :4], axis=2, keepdims=True)


def pack(rgb: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    image = np.hstack([rgb[0], rgb[1]])
    noisy = image.astype('f')+rng.standard_normal(image.shape, dtype=np.float32)*(1.6*noise)
    bgr = cv2.cvtColor(np.clip(noisy, 0, 255).astype('uint8'), cv2.COLOR_RGB2BGR)
    # No chroma resampling across the two-eye seam. 544 is a multiple of the DCT block.
    ok, encoded = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 96, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                           cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise ValueError('JPEG encoding failed')
    return encoded


def unpack(encoded: np.ndarray | bytes) -> np.ndarray:
    buf = np.frombuffer(encoded, np.uint8) if isinstance(encoded, bytes) else encoded
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (448, 1088, 3):
        raise ValueError('Bad stereo pair')
    return np.stack(np.hsplit(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 2))


def export(folder: Path, dest: Path) -> Path:
    folder, dest = Path(folder), Path(dest)
    info = json.loads((folder/'result.json').read_text())
    domain = restore_domain(info)
    receipt = json.loads((folder/'audit.json').read_text())
    if not info['eligible'] or receipt['steps'] != info['samples'] or max(receipt['errors'].values()) > 1e-8:
        raise ValueError('Rejected episode')
    for k in ('world.npz', 'telemetry.npz', 'result.json'):
        if receipt['inputs'][k] != digest(folder/k):
            raise ValueError('Record changed since audit')
    return write_cache(folder, dest, domain, info['source'], digest(folder/'audit.json'))


def write_cache(folder: Path, dest: Path, domain: Domain, source: str, audit_digest: str) -> Path:
    """Shared codec for data admitted by the version-specific replay verifier."""
    dest.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng([domain.seed, 312])
    with np.load(folder/'telemetry.npz') as sensor:
        values = {k: sensor[k].astype('f') for k in CHANNELS}
        desired = sensor['desired'].astype('f')
    distort(values, domain.noise, rng)
    for k, x in values.items():
        if len(x) != len(desired) or not np.isfinite(x).all():
            raise ValueError('Invalid channel: '+k)
    from dataclasses import asdict

    from coforobo.telemetry import privileged
    with np.load(folder/'world.npz') as world:
        poses, dose, fields = world['qpos'], world['dose'], world['fields']
        labels = privileged(world,asdict(domain),len(range(domain.rgb_lag_ms,len(poses),100)))
    m, _ = domain.build()
    eyes = Eyes(m)
    frames,depths = [],[]
    try:
        for j, t in enumerate(range(0, len(poses), 100)):
            # Use only data available before this integration, never post-step dose.
            rgb = eyes.frame(poses[t], fields[j], dose[t-1] if t else 0., t).rgb
            depths.append(eyes.simulator_depth_mm())
            jpeg = pack(rgb, domain.noise, rng)
            restored = unpack(jpeg)
            if np.std(restored, axis=(1, 2, 3)).min() < 5.:
                raise ValueError('Blank camera')
            frames.append(jpeg)
    finally:
        eyes.close()
    from coforobo.lerobot21 import Writer, checksum
    writer = Writer(dest)
    writer.add(values,desired,frames,domain.lag_ms,domain.rgb_lag_ms,[m.actuator(i).name for i in range(m.nu)],
               depth=depths,stereo_depth=True,depth_source='simulator',labels=labels,
               source=dict(seed=domain.seed,audit=audit_digest))
    writer.finish()
    data = Episode(dest)
    for i in range(len(data)):
        x, y, mask = data.sample(i)
        if not mask[0] or not np.isfinite(y).all() or x['sensors'].shape != (10, 221):
            raise ValueError('Broken action alignment')
    report = dict(source=source, seed=domain.seed, stress=bool(domain.pulse), samples=len(poses),
                  codec='LeRobot v2.1 / AV1 yuv420p GOP2 CRF30',
                  stereo=len(frames), decisions=len(data), sha256=checksum(dest), audit=audit_digest,
                  sensor_order=JOINTS, actuator_order=[m.actuator(i).name for i in range(m.nu)])
    save(dest/'ready.json', report)
    return dest


class Episode:
    """Only RGB, proprioception and strictly earlier issued motor targets enter x."""
    def __init__(self, path: Path, episode: int=0) -> None:
        from coforobo.lerobot21 import Recording
        self.recording = None
        if Path(path).is_dir() and (Path(path)/'meta/info.json').exists():
            record = self.recording = Recording(path,episode)
            if record.rgbd:
                raise ValueError('Expected stereo, not RGB-D')
            self.lag,self.rgb_lag,self.decisions = record.lag,record.rgb_lag,record.decisions
            return
        if episode:
            raise IndexError(episode)
        path = Path(path)/'data.npz' if Path(path).is_dir() else path
        with np.load(path, allow_pickle=False) as data:
            self.desired = data['desired']
            self.channels = np.concatenate([data[k].reshape(len(self.desired), -1) for k in CHANNELS], axis=1)
            self.buf, self.offset = data['jpeg'], data['offset']
            self.lag, self.rgb_lag = int(data['lag']), int(data['rgb_lag'])
        if self.lag < 1 or not 1 <= self.rgb_lag < 100:
            raise ValueError('Invalid sensor lag')
        self.decisions = np.arange(self.rgb_lag, len(self.desired), 100)
        if len(self.offset)-1 != (len(self.desired)+99)//100:
            raise ValueError('Missing exposure')

    def __len__(self) -> int:
        return len(self.decisions)

    def sample(self, i: int) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if not 0 <= i < len(self):
            raise IndexError(i)
        t = self.decisions[i]
        history = np.maximum(0, t-np.arange(9, -1, -1)*10-self.lag)
        if self.recording is not None:
            r = self.recording
            x = dict(rgb=r.stereo(i),sensors=r.history[i].copy(),previous=r.state[i,-45:].copy())
            if r.has_depth and r.depth_key=='observation.images.depth_mm':
                mm = r.depth_frame(i)
                x.update(depth=mm.astype('f')/1000.,depth_valid=mm>0)
            return x,*r.targets(i)
        else:
            a, b = self.offset[i:i+2]
            rgb = unpack(self.buf[a:b])
        x = dict(rgb=rgb, sensors=self.channels[history], previous=self.desired[t-1].copy())
        ahead = t+np.arange(30)*20
        valid = ahead < len(self.desired)
        y = self.desired[np.minimum(ahead, len(self.desired)-1)]
        return x, y, valid
