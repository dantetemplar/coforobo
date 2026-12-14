"""One on-policy WBC-Mjlab rollout. Invoke with wbc/.venv; PPO updates run in the parent."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.common.barista import VERSION, run_warp
from experiments.ppo.rollout import rewards as physical_rewards
from experiments.ppo.ppo import Agent, Residual


def score(log, decisions, success):
    return physical_rewards(log, None, decisions, success)


def rollout(folder):
    from coforobo.policies.policy_warp import ManagerBasedRlEnv, run
    from coforobo.policies.run_stream import create_actor
    from experiments.common.appearance import warp_camera
    from experiments.feedback.feedback_warp import feedback_config

    job = json.loads((folder/'condition.json').read_text())
    checkpoint = torch.load(job['checkpoint'], map_location='cpu', weights_only=True)
    if checkpoint['config'].get('criterion') != VERSION or job.get('criterion') != VERSION:
        raise ValueError('Different task version')
    agent = Agent()
    agent.load_state_dict(checkpoint['model'])
    agent.eval()
    actor = create_actor('stream_v1')
    env = ManagerBasedRlEnv(cfg=feedback_config(actor, job['scene']), device='cpu')
    target = folder/'world.npz'
    try:
        if abs(env.sim.mj_model.body('holder/basket').mass.item()-.380) > 1e-8:
            raise ValueError('Expected fixed 380 g holder')
        low = env.action_manager.get_term('joint_pos')
        order = low.controller.state.order
        residual = Residual(agent, order, deterministic=job['mode'] != 'train')
        base_act = actor.act

        def corrected(rgb, encoders):
            if not residual.records:
                # ManagerBasedRlEnv.reset(seed=42) reseeds torch.
                torch.manual_seed(job['noise_seed'])
            chunk, weights, novelty = base_act(rgb, encoders)
            packet = low.bus.read(env.sim.data.sensordata[0].cpu().numpy())
            np.testing.assert_allclose(packet.q[order], encoders, atol=1e-6)
            return residual.adjust(packet, chunk, actor.log[-1][3]), weights, novelty

        actor.act = corrected
        with warp_camera(env, job['scene']) as camera:
            log, report = run_warp(run, env, actor, camera, job['scene'], job['push'], target)
    finally:
        env.close()
    rewards = score(log, len(residual.records), report['task_success'])
    if job['mode'] == 'train':
        np.savez_compressed(folder/'batch.npz', **residual.batch(rewards))
    result = dict(job, **report, decisions=len(rewards), reward=float(rewards.sum()))
    with (folder/'result.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    rollout(parser.parse_args().folder)
