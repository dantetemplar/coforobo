"""Re-render H2 eye inputs from Warp telemetry, then reconstruct nominal policy commands.

This is not a new physics rollout. Run --render in the pinned wbc environment
(MuJoCo 3.11), then replay in the CPU project. The actor never receives the
simulation state, only the reconstructed stereo pairs and encoder history.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_warp import NIGHT, check, load, require


def render(log):
    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(NIGHT.parent / 'pickup.xml'))
    model.body('grinder').pos[:2] += log['grinder_xy']
    data = mj.MjData(model)
    frames = []
    with mj.Renderer(model, height=448, width=544) as renderer:
        for ms in log['image_ms']:
            require(ms % 20 == 0, 'Unknown sensor timestamp')
            data.qpos[:] = log['qpos_before'][ms//20]
            mj.mj_forward(model, data)
            views = []
            for name in ('head_left', 'head_right'):
                renderer.update_scene(data, camera=name)
                views.append(renderer.render())
            frames.append(np.stack(views))
    return dict(rgb=np.stack(frames), image_ms=log['image_ms'], renderer=mj.__version__)


def replay(joints, frames, times, method, *, residual_frames=None):
    from coforobo.policies.chunk_bridge import ChunkBridge
    from coforobo.policies.run_stream import create_actor
    policy = create_actor(method)
    cursor = 0
    if residual_frames is not None:
        # Offline only: hold DINO frames fixed and vary just the GRU's image.
        require(residual_frames.shape == frames.shape, 'Residual view shape mismatch')
        crop = policy.residual_pixels

        def substitute(rgb):
            require(cursor > 0 and times[cursor-1] == bridge.samples, 'GRU image timing mismatch')
            return crop(residual_frames[cursor-1])

        policy.residual_pixels = substitute

    def camera():
        nonlocal cursor
        require(cursor < len(times) and times[cursor] == bridge.samples, 'Different image request')
        image = frames[cursor]
        cursor += 1
        return image, None

    bridge = ChunkBridge(policy, camera, .02)
    with redirect_stdout(io.StringIO()):
        actions = np.stack([bridge.step(q) for q in joints]).astype(np.float32)
    require(cursor == len(times), 'Unused observations')
    return actions, bridge.telemetry()


def compare(log, actions, extra):
    for key in ('stream_active', 'stream_locked', 'action_keys', 'image_ms'):
        np.testing.assert_array_equal(log[key], extra[key], err_msg=key)
    require(actions.shape == log['actions'].shape, 'Incomplete actions')
    error = np.abs(log['actions'].astype(float)-actions)
    require(np.isfinite(error).all(), 'Invalid reconstructed commands')
    result = dict(steps=len(actions), images=len(extra['image_ms']),
                  exact_actions=bool(np.array_equal(actions, log['actions'])),
                  max_rad=float(error.max()), rms_rad=float(np.sqrt(np.mean(error**2))),
                  worst_step=int(error.max(axis=1).argmax()),
                  max_code_error=float(np.abs(log['stream_code']-extra['stream_code']).max()))
    # Small rounding differences in EGL can propagate through the networks.
    # These are command-parity checks, not replacements for the force limits.
    require(result['max_rad'] < .005 and result['rms_rad'] < .0005, 'Excess action drift')
    return result


def reconstruct(log, views, method='stream_v1'):
    import torch
    torch.set_num_threads(2)
    np.testing.assert_array_equal(views['image_ms'], log['image_ms'])
    require(views['rgb'].shape == (len(log['image_ms']), 2, 448, 544, 3), 'Bad stereo shape')
    require(views['rgb'].dtype == np.uint8, 'Expected RGB8')
    actions, telemetry = replay(log['qpos_before'][:, 7:52], views['rgb'], views['image_ms'], method)
    result = compare(log, actions, telemetry)
    result.update(renderer=str(views['renderer']), method=method)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, default=NIGHT / 'warp_stream_v1.npz')
    parser.add_argument('--views', type=Path, default=NIGHT / 'warp_views.npz')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--method', default='stream_v1')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    log = load(args.log)
    check(log)
    if args.render:
        views = render(log)
        temporary = args.views.with_suffix('.partial.npz')
        np.savez_compressed(temporary, **views)
        temporary.replace(args.views)
        print(args.views, views['renderer'], views['rgb'].shape)
    else:
        result = reconstruct(log, load(args.views), args.method)
        text = json.dumps(result, indent=2, allow_nan=False)
        if args.report:
            args.report.write_text(text)
        print(text)
