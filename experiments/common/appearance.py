"""Render the same state of the passive coffee surface in scene and stereo cameras."""
from contextlib import contextmanager

import mujoco as mj
import numpy as np

from experiments.common.policy import OUT

VERSION = 'grounds-v1'


def grounds(model, fill):
    # Only a visual geom. Mass and contact properties stay fixed. Only RGB reaches the actor.
    if not np.isfinite(fill) or not 0 <= fill <= 1:
        raise ValueError('Invalid coffee fill')
    model.geom('grounds').rgba[3] = min(1., 2.*float(fill))


def before(dose, index):
    """The pose at i precedes the i-th integration, whose dose is stored at i."""
    return 0. if index == 0 else float(dose[index-1])


def stereo(renderer, model, data, fill):
    grounds(model, fill)
    frames = []
    for name in ('head_left', 'head_right'):
        renderer.update_scene(data, camera=name)
        frames.append(renderer.render())
    return np.stack(frames)


@contextmanager
def rig(scene):
    model = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
    model.body('grinder').pos[:2] += scene[3:]
    data = mj.MjData(model)
    with mj.Renderer(model, height=448, width=544) as renderer:
        def capture(qpos, fill):
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            return stereo(renderer, model, data, fill)
        yield capture


@contextmanager
def warp_camera(env, scene, *, record=None):
    """Only RGB leaves the rendering boundary; filling is from the last solved WBC step."""
    monitor = env.reward_manager.get_term_cfg('coffee_contact').func
    frames = []
    with rig(scene) as capture:
        def read():
            fill = monitor.fill.item()/monitor.duration
            rgb = capture(env.sim.data.qpos[0].cpu().numpy(), fill)
            if record is not None:
                frames.append((rgb, fill))
            return rgb, None
        try:
            yield read
        finally:
            if frames:
                pairs, levels = zip(*frames, strict=True)
                with record.open('xb') as f:
                    np.savez_compressed(f, rgb=np.stack(pairs), image_fill=levels, appearance=VERSION)


def check_exposures(log):
    if 'appearance' not in log:
        return  # Pre-fix archive: no claim that its images include the grounds.
    if str(log['appearance']) != VERSION:
        raise ValueError('Unknown camera version')
    stride = round(1000*float(log['dt']))
    ticks = log['image_ms']
    if (stride not in (1, 20) or ticks.ndim != 1 or len(ticks) == 0 or ticks[0] != 0
            or (np.diff(ticks) <= 0).any() or (ticks % stride).any()
            or ticks[-1] > len(log['dose'])*stride or len(ticks) != len(log['rgb'])
            or log['image_fill'].shape != ticks.shape):
        raise ValueError('Mismatched exposures')
    expected = [before(log['dose'], t//stride) for t in ticks]
    np.testing.assert_allclose(log['image_fill'], expected, atol=1e-7, rtol=0.)


def warp_frames(log, folder):
    if (folder/'stereo.npz').exists():
        with np.load(folder/'stereo.npz') as data:
            log.update(dict(data))
        check_exposures(log)
    if 'appearance' not in log:
        # Old trials physically recorded an empty-looking basket. Keep their audits reproducible.
        from coforobo.policies.reconstruct_warp import render
        return render(log)['rgb']
    with rig(log['scene']) as capture:
        frames = []
        for k, ms in enumerate(log['image_ms']):
            rendered = capture(log['qpos_before'][ms//20], before(log['dose'], ms//20))
            if np.abs(rendered.astype(np.int16)-log['rgb'][k]).max() > 2:
                raise ValueError(f'Warp stereo replay mismatch: {ms} ms')
            frames.append(rendered)
    return np.stack(frames)
