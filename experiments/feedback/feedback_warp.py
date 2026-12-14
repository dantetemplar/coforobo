"""Live H2 stereo and hardware-like feedback in one WBC-Mjlab CPU world."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo_wbc.register import pickup_spec
from coforobo.policies.policy_warp import (ManagerBasedRlEnv, PolicyActionCfg, StabilizedPosition,
                         configure, run)
from coforobo.policies.run_stream import create_actor
from experiments.common.appearance import warp_camera
from experiments.common.barista import run_warp
from experiments.common.controller import Controller
from experiments.common.dex3 import WarpSkin
from experiments.common.fusion import FOLDER
from experiments.common.policy import EARLY, OUT
from experiments.common.proprio import SensorBus, instrument


class FeedbackAction(StabilizedPosition):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.controller = Controller()
        self.servo = self.controller.servo
        self.skin = WarpSkin(env.sim)
        self.bus = SensorBus(env.sim.mj_model, 'robot/')
        self.touch_observer = None
        self.packet_observer = None
        if self.steps != 20 or self.dt != .02:
            raise ValueError('Expected 20 x 1 ms WBC control')

    def apply_actions(self):
        # Warp computes these readings before integration. mjlab also refreshes
        # the sensors at each 50 Hz observation boundary. No floating-base
        # qpos, qvel or bias from the environment is passed to the controller.
        sensors = self.simulation.data.sensordata[0].cpu().numpy()
        if self.controller.history:
            self.bus.latch(sensors, self.skin.read())
        packet = self.bus.read(sensors)
        if self.touch_observer is not None:
            self.touch_observer(packet.touch[0])
        if self.packet_observer is not None:
            self.packet_observer(packet)
        command = self.controller.command(packet, next(self.chunk), self.speed)
        self._entity.set_joint_position_target(torch.tensor(command[None], dtype=torch.float32),
                                               joint_ids=self._target_ids)


class FeedbackCfg(PolicyActionCfg):
    def build(self, env):
        return FeedbackAction(self, env)


def encoders(env):
    action = env.action_manager.get_term('joint_pos')
    indices = action.bus.q[action.controller.state.order]
    return env.sim.data.sensordata[:, indices.tolist()]


def feedback_config(policy, scene):
    cfg = configure(policy, scene, EARLY.cap_mm)
    cfg.scene.entities['robot'].spec_fn = lambda: instrument(pickup_spec())
    cfg.actions['joint_pos'] = FeedbackCfg(entity_name='robot', actuator_names=('.*',),
                                           use_default_offset=False, relief_mm=EARLY.cap_mm)
    cfg.observations['actor'].terms['encoders'].func = encoders
    return cfg


class PacketBridge:
    """Adapt ChunkBridge's 50 Hz encoder interface to 1 kHz hardware packets."""
    needs_image = True

    def __init__(self, actor, action):
        self.actor, self.action = actor, action
        self.start = actor.start
        self.action.packet_observer = actor.observe_packet
        self.packets = []

    def act(self, rgb, joints):
        action = self.action
        packet = action.bus.read(action.simulation.data.sensordata[0].cpu().numpy())
        order = action.controller.state.order
        np.testing.assert_allclose(packet.q[order], joints, atol=1e-6)
        self.packets.append(packet)
        return self.actor.act_packet(rgb, packet, order)

    def remember(self, encoders):
        # The Transformer already samples full packets from apply_actions.
        pass

    def diagnostics(self):
        from experiments.common.proprio import Packet
        stream = {'decision_'+k: np.stack([getattr(p, k) for p in self.packets]) for k in Packet.__annotations__}
        return dict(**stream, **self.actor.diagnostics())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', type=Path, default=OUT/'94126_00/condition.json')
    parser.add_argument('--output', type=Path, default=FOLDER/'barista_warp')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--student', type=Path, help='Use learned memory and hand actions, without teacher gates')
    group.add_argument('--transformer', type=Path, help='Predict joint targets from stereo and packet history')
    parser.add_argument('--joint', type=Path, help='Joint PPO head to load together with --transformer')
    args = parser.parse_args()
    if args.joint and not args.transformer:
        parser.error('--joint requires --transformer')
    job = json.loads(args.condition.read_text())
    if args.joint:
        from experiments.ppo.joint_policy import load_actor
        policy = load_actor(args.transformer, args.joint)
    elif args.transformer:
        from experiments.transformer.attn_actor import TransformerActor
        policy = TransformerActor(args.transformer)
    elif args.student:
        from experiments.transformer.student import Student
        policy = Student(args.student)
    else:
        policy = create_actor('stream_v1')
    env = ManagerBasedRlEnv(cfg=feedback_config(policy, job['scene']), device='cpu')
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        action = env.action_manager.get_term('joint_pos')
        np.testing.assert_array_equal(action._target_ids.cpu().numpy(), np.arange(45))
        if args.transformer:
            with (args.output/'transformer.json').open('x') as out:
                json.dump(dict(models=policy.models, condition=job), out, indent=2)
            policy = PacketBridge(policy, action)
        elif args.student:
            action.touch_observer = policy.observe_touch
            with (args.output/'student.json').open('x') as out:
                json.dump(dict(models=policy.models, condition=job), out, indent=2)
        with warp_camera(env, job['scene'], record=args.output/'stereo.npz') as camera:
            try:
                _, report = run_warp(run, env, policy, camera, job['scene'], job['disturbance'],
                                     args.output/'world.npz')
                with (args.output/'result.json').open('x') as out:
                    json.dump(report, out, indent=2, allow_nan=False)
                if not report['task_success']:
                    raise RuntimeError(report['failure'])
            finally:
                action.controller.save(args.output/'telemetry.npz')
    finally:
        env.close()


if __name__ == '__main__':
    main()
