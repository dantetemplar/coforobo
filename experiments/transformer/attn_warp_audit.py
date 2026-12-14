"""Re-render stereo in WBC's MuJoCo version; verify direct actions and low-level servo separately."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.night.audit_warp import load, require
from experiments.common.appearance import warp_frames
from experiments.transformer.attn_actor import TransformerActor
from experiments.common.barista import assess
from experiments.common.policy import OUT
from experiments.common.proprio import Packet, actuator_map
from experiments.common.replay_servo import replay_warp


def verify(root, joint=None, folder=None):
    require(mj.__version__ == '3.11.0', 'Use wbc/.venv')
    torch.set_num_threads(2)
    folder = folder or (joint.parent if joint else root)/'wbc'
    log = load(folder/'world.npz')
    data = load(folder/'telemetry.npz')
    job = json.loads((folder/'transformer.json').read_text())
    scene = job['condition']['scene']
    push = job['condition']['disturbance']
    np.testing.assert_array_equal(log['scene'], scene)
    if push is not None:
        np.testing.assert_array_equal(log['disturbance'], push)
    report = assess(log, scene, push)
    require(len(log['actions']) == 1400 and len(data['touch']) == 28000, 'Not a full WBC rollout')
    np.testing.assert_array_equal(log['image_ms'], np.arange(0, 28000, 100))
    if joint:
        from experiments.ppo.joint_policy import load_actor
        actor = load_actor(root, joint)
    else:
        actor = TransformerActor(root)
    require(job['models'] == actor.models, 'Mismatched policy checkpoints')
    order = actuator_map(mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml')))
    np.testing.assert_allclose(log['decision_q'][:, order], log['qpos_before'][::5, 7:52], atol=1e-6)
    frames = warp_frames(log, folder)
    commands = []
    for i, rgb in enumerate(frames):
        packet = Packet(**{key: log['decision_'+key][i] for key in Packet.__annotations__})
        chunk, _, _ = actor.act_packet(rgb, packet, order)
        commands.append(chunk[19::20])
        for k in range(i*100, (i+1)*100):
            actor.observe_packet(Packet(**{key: data[key][k] for key in Packet.__annotations__}))
    telemetry = actor.diagnostics()
    for key in ('motor_query', 'waiting'):
        np.testing.assert_array_equal(telemetry[key], log[key])
    if joint:
        np.testing.assert_allclose(telemetry['joint_delta_rad'], log['joint_delta_rad'], atol=1e-5, rtol=0.)
    errors = abs(np.vstack(commands).astype(np.float32)-log['actions'])
    peak = float(errors.max())
    rms = float(np.sqrt(np.mean(errors**2)))
    require(peak < .005 and rms < .0005, 'Excess WBC command drift')
    return dict(task=report, decisions=len(commands), steps=len(errors), wait_ms=int(log['waiting'].sum()*100),
                max_rad=peak, rms_rad=rms, servo=replay_warp(folder))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--joint', type=Path)
    p.add_argument('--folder', type=Path, help='Explicit experiment directory containing world.npz')
    args = p.parse_args()
    result = verify(args.root, args.joint, args.folder)
    receipt = (args.folder or (args.joint.parent if args.joint else args.root)/'wbc')/'replay.json'
    if not receipt.exists():
        with receipt.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
    print(result)
