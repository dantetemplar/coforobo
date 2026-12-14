"""Reconstruct the student in wbc/.venv from re-rendered stereo, encoders and recorded touch."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.night.audit_warp import load, require
from coforobo.policies.chunk_bridge import ChunkBridge
from experiments.common.appearance import warp_frames
from experiments.common.barista import assess
from experiments.common.policy import OUT
from experiments.common.proprio import actuator_map
from experiments.common.replay_servo import replay_warp
from experiments.transformer.student import Student


def verify(root):
    require(mj.__version__ == '3.11.0', 'Use wbc/.venv for this reconstruction')
    torch.set_num_threads(2)
    folder = root/'wbc'
    log = load(folder/'world.npz')
    data = load(folder/'telemetry.npz')
    job = json.loads((folder/'student.json').read_text())
    scene = job['condition']['scene']
    disturbance = job['condition']['disturbance']
    np.testing.assert_array_equal(log['scene'], scene)
    if disturbance is not None:
        np.testing.assert_array_equal(log['disturbance'], disturbance)
    metrics = assess(log, scene, disturbance)
    require(len(log['actions']) == 1400 and len(data['touch']) == 28000, 'Not a full WBC rollout')
    np.testing.assert_array_equal(log['image_ms'], np.arange(0, 28000, 100))
    actor = Student(root)
    require(job['models'] == actor.models, 'Mismatched policy checkpoints')
    images = iter(warp_frames(log, folder))
    bridge = ChunkBridge(actor, lambda: (next(images), None), .02)
    robot = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    order = actuator_map(robot)
    commands = []
    with redirect_stdout(io.StringIO()):
        for i in range(0, 28000, 20):
            commands.append(bridge.step(data['q'][i, order]))
            for touch in data['touch'][i:i+20, 0]:
                actor.observe_touch(touch)
    telemetry = bridge.telemetry()
    for key in ('action_keys', 'image_ms', 'waiting'):
        np.testing.assert_array_equal(log[key], telemetry[key], err_msg=key)
    error = np.abs(np.asarray(commands, dtype=np.float32)-log['actions'])
    peak = float(error.max())
    rms = float(np.sqrt(np.mean(error**2)))
    require(peak < .005 and rms < .0005, 'Excess WBC command drift')
    return dict(task=metrics, steps=len(commands), images=len(telemetry['image_ms']),
                peak_rad=peak, rms_rad=rms, servo=replay_warp(folder))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=OUT/'student_01')
    args = p.parse_args()
    result = verify(args.root)
    receipt = args.root/'wbc/replay.json'
    if not receipt.exists():
        with receipt.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
    print(result)
