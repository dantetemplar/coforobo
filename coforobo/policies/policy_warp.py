"""Run the learned policy online in Wbc-H2-Pickup (one CPU world, no reference clip)."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.registry import load_env_cfg

from coforobo_h2 import model as h2_model
from coforobo_wbc import OUT, PICK_TASK, PICK_XML, STATION_XML
from coforobo_wbc.task import grip_loads, readings
from coforobo.policies.chunk_bridge import ChunkBridge
from coforobo.world.h2_servo import Servo
from coforobo.policies.motor_policy import MotorPolicy
from coforobo.perception.stereo_model import CENTER, SCALE, StereoNet


class StabilizedPosition(JointPositionAction):
    """Interpolate 50 Hz actions with the robot-only compensator at physics rate."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.simulation = env.sim
        observer = None
        if cfg.wrist_observer:
            from coforobo.world.wrist_observer import WristObserver
            observer = WristObserver(cfg.wrist_observer)
        self.servo = Servo(h2_model.load(PICK_XML), cfg.relief_mm, observer=observer)
        self.previous = env.scene['robot'].data.default_joint_pos[0].cpu().numpy().copy()
        self.robot = mj.MjData(self.servo.model)
        self.steps = env.cfg.decimation
        self.dt = env.step_dt

    def process_actions(self, actions):
        super().process_actions(actions)
        desired = self._processed_actions[0].cpu().numpy().astype(float)
        self.speed = (desired - self.previous) / self.dt
        self.chunk = iter(np.linspace(self.previous, desired, self.steps + 1)[1:])
        self.previous = desired

    def apply_actions(self):
        # Only robot state is copied to the inverse dynamics model.
        data, model = self.robot, self.servo.model
        data.qpos[:] = self.simulation.data.qpos[0, :model.nq].cpu().numpy()
        data.qvel[:] = self.simulation.data.qvel[0, :model.nv].cpu().numpy()
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        command = self.servo.command(next(self.chunk), self.speed, data.qpos, data.qvel, data.qfrc_bias)
        self._entity.set_joint_position_target(torch.tensor(command[None], dtype=torch.float32),
                                               joint_ids=self._target_ids)


@dataclass(kw_only=True)
class PolicyActionCfg(JointPositionActionCfg):
    relief_mm: float = 0.
    wrist_observer: str | None = None

    def build(self, env):
        return StabilizedPosition(self, env)


def configure(policy, scene, relief_mm=0., wrist_observer=None):
    cfg = load_env_cfg(PICK_TASK, play=True)
    model = h2_model.load(PICK_XML)
    names = [model.joint(j).name for j in model.actuator_trnid[:, 0]]
    cfg.scene.entities['robot'].init_state.joint_pos = dict(zip(names, policy.start.tolist(), strict=True))
    holder = cfg.scene.entities['holder'].init_state
    angle = np.deg2rad(scene[2] - 45) / 2
    holder.pos = (scene[0], scene[1], holder.pos[2])
    holder.rot = (np.cos(angle), 0., 0., np.sin(angle))

    def station():
        spec = mj.MjSpec.from_file(str(STATION_XML))
        spec.body('grinder').pos[:2] += scene[3:]
        return spec

    cfg.scene.entities['station'].spec_fn = station
    # No motion file, teacher observations, reference offsets or tracking rewards.
    cfg.commands = {}
    cfg.actions = {'joint_pos': PolicyActionCfg(entity_name='robot', actuator_names=('.*',),
                                                 use_default_offset=False, relief_mm=relief_mm,
                                                 wrist_observer=wrist_observer)}
    cfg.observations = {'actor': ObservationGroupCfg(terms={
        'encoders': ObservationTermCfg(func=lambda env: env.scene['robot'].data.joint_pos)})}
    cfg.rewards = {'coffee_contact': cfg.rewards['coffee_contact']}
    cfg.terminations = {'time_out': cfg.terminations['time_out']}
    cfg.episode_length_s = 32.
    return cfg


@contextmanager
def head_sensor(env, scene, tracking):
    # Render the *current* Warp world in the equivalent lit XML. Only pixels
    # and head calibration are passed on, never passive object coordinates.
    model = mj.MjModel.from_xml_path(str(OUT / 'pickup.xml'))
    model.body('grinder').pos[:2] += scene[3:]
    data = mj.MjData(model)
    with mj.Renderer(model, height=448, width=544) as renderer:
        def read():
            data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            mj.mj_forward(model, data)
            if tracking:
                from coforobo.perception.head_camera import capture
                pair = capture(renderer, data)
                return pair.rgb, pair
            frames = []
            for camera in ('head_left', 'head_right'):
                renderer.update_scene(data, camera=camera)
                frames.append(renderer.render())
            return np.stack(frames), None
        yield read


@torch.no_grad()
def run(env, policy, camera, seconds, feedback=None, disturbance=None, dino=False, output=None,
        stream=None, scene=None, guard_grip=False):
    guard = None
    if guard_grip:
        from coforobo.policies.grip_guard import GripGuard
        guard = GripGuard()
        if env.step_dt != .02 or not dino or not output:
            raise ValueError('Grip guard requires 50 Hz DINO/stream and an explicit archive path')
        if Path(output).exists() or Path(output).with_suffix('.partial.npz').exists():
            raise FileExistsError('Refusing to overwrite guarded trial evidence')
    net = None if dino else StereoNet(OUT / 'vision/stereo_net.npz')
    bridge = ChunkBridge(policy, camera, env.step_dt) if dino else None
    obs, _ = env.reset(seed=42)
    np.testing.assert_allclose(obs['actor'][0].numpy(), policy.start, atol=1e-6)
    monitor = env.reward_manager.get_term_cfg('coffee_contact').func
    log = []
    servo = env.action_manager.get_term('joint_pos').servo
    states, relief, thumb_error = [], [], []
    if disturbance is not None:
        start_ms, fx, fy = disturbance
        start = round(start_ms / (1000*env.step_dt))
        if abs(start*1000*env.step_dt - start_ms) > 1e-6 or not 1200 < start_ms < 3200:
            raise ValueError('Choose an integer WBC step after the first observation')
        if not 0 < np.hypot(fx, fy) <= 15.:
            raise ValueError('Expected a finite nonzero force of up to 15 N')
    def interrupted(error):
        # Record all completed control intervals for diagnosis, but never
        # publish a partial trajectory at the successful archive path.
        if output is None or not log:
            return
        _, commands, xyz, grip, travel, fork, pad, dose = map(np.array, zip(*log))
        partial = Path(output).with_suffix('.partial.npz')
        guard_data = {}
        if guard is not None:
            guard_data = dict(guard_tripped=guard.tripped, terminal_hand=obs['actor'][0, 24:31].numpy(),
                              scene=scene, disturbance=disturbance if disturbance is not None else [])
        np.savez_compressed(partial, interrupted=True, error=str(error), dt=env.step_dt, **guard_data,
                            actions=commands, qpos_before=states[:len(log)], basket_xyz=xyz,
                            grip_n=grip, travel=travel, fork_n=fork, pad_n=pad, dose=dose,
                            thumb_error=thumb_error, relief_mm=relief)

    for i in range(round(seconds / env.step_dt)):
        states.append(env.sim.data.qpos[0].cpu().numpy().copy())
        state = None
        pair = None
        if dino:
            try:
                target = bridge.step(obs['actor'][0].numpy())
            except (ValueError, RuntimeError) as error:
                interrupted(error)
                raise
        elif policy.needs_image or (feedback and policy.seen and feedback.needs_image):
            rgb, pair = camera()
        if not dino and policy.needs_image:
            state = net(rgb)
            print('Stereo estimate:', CENTER + SCALE * state, flush=True)
        if feedback and (policy.seen or policy.needs_image):
            feedback.update(policy, pair, state)
            if feedback.steps == 101:
                print('Corrected:', CENTER + SCALE * feedback.target, flush=True)
        if disturbance is not None and i in (start, start+1):
            # External disturbance in the simulator for one 20 ms control step.
            wrench = torch.zeros(1, 1, 3)
            if i == start:
                wrench[0, 0, :2] = torch.tensor([fx, fy])
            env.scene['holder'].write_external_wrench_to_sim(wrench, torch.zeros_like(wrench))
        if not dino and not policy.finished:
            chunk, _ = policy.act(obs['actor'][0].numpy(), state)
            target = chunk[-1]
        action = torch.tensor(target[None], dtype=torch.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any():
            interrupted('Early termination')
            raise RuntimeError('Early termination')
        travel, fork, pad = (x.item() for x in readings(env))
        grip = grip_loads(env)[0].numpy().copy()
        xyz = env.scene['holder'].data.body_link_pos_w[0, 0].numpy().copy()
        dose = monitor.fill.item() / monitor.duration
        relief.append(servo.relief * 1000.)
        thumb_error.append(float(target[servo.thumb] - obs['actor'][0, servo.thumb].item()))
        log.append((np.nan if dino else policy.progress, action[0].numpy(), xyz, grip, travel, fork, pad, dose))
        if guard is not None and guard.update(action[0, 24:31].numpy(), obs['actor'][0, 24:31].numpy()):
            message = 'Grip guard: insufficient or uneven finger compression'
            interrupted(message)
            raise RuntimeError(message)
        if i % 50 == 0:
            print(f'{i*env.step_dt:.2f}s z={xyz[2]:.4f} grip={grip.round(1)} '
                  f'fork={fork:.2f} pad={pad:.2f} dose={dose:.0%}', flush=True)
    progress, actions, xyz, grip, travel, fork, pad, dose = map(np.array, zip(*log))
    name = 'live_warp_dino' if dino else ('live_warp_feedback' if feedback else 'live_warp')
    if stream:
        name = f'live_warp_{stream}'
    if feedback and feedback.gated:
        name += '_gated'
    if disturbance is not None:
        name += '_push'
    if seconds > 7:
        name += '_full'
    if servo.max_relief:
        name += f'_relief_{servo.max_relief*1000:g}mm'
    extra = bridge.telemetry() if bridge is not None else {'progress': progress}
    if guard is not None:
        extra.update(guard_tripped=guard.tripped, terminal_hand=obs['actor'][0, 24:31].numpy())
    if servo.observer is not None:
        name += '_observer'
        extra.update(wrist_weights=servo.observer.weights, wrist_intercept=servo.observer.intercept)
    if output is None:
        (OUT / 'live').mkdir(exist_ok=True)
    destination = output or OUT / 'live' / f'{name}.npz'
    if scene is not None:
        extra.update(scene=scene, grinder_xy=scene[3:])
    if disturbance is not None:
        extra['disturbance'] = disturbance
    np.savez_compressed(destination, **extra, actions=actions, basket_xyz=xyz,
                        grip_n=grip, travel=travel, fork_n=fork, pad_n=pad, dose=dose,
                        qpos_before=states, dt=env.step_dt, thumb_error=thumb_error, relief_mm=relief,
                        max_relief_mm=servo.max_relief*1000., picked=monitor.picked.item(),
                        hold_frames=monitor.hold.item())
    print(f'Lift {(xyz[-1, 2]-xyz[0, 2])*1000:.1f} mm, peak fork {fork.max():.2f} N, '
          f'pad {pad.max():.2f} N, button {travel.max()*1000:.2f} mm, dose {dose[-1]:.0%}')
    if not monitor.picked.item() or xyz[-1, 2]-xyz[0, 2] < .11 or grip[-1].min() <= .5:
        raise RuntimeError('No verified grasp and lift')
    if seconds > 7 and (monitor.hold.item() < 75 or np.ptp(xyz[-75:], axis=0).max() > .006):
        raise RuntimeError('Incomplete cycle')
    if fork.max() > 12 or pad.max() > 6 or travel.max() > .008:
        raise RuntimeError('Exceeded force or travel limit')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=float, nargs=5, default=[.384, .057, 48, .004, -.003])
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--feedback', action='store_true')
    perturbation = parser.add_mutually_exclusive_group()
    perturbation.add_argument('--push', action='store_true')
    perturbation.add_argument('--wrench', nargs=3, type=float, metavar=('MS', 'FX', 'FY'),
                              help='Timed external force on tool, held for exactly one WBC step')
    parser.add_argument('--gated', action='store_true', help='Enable feedback with the motion gate')
    parser.add_argument('--dino', action='store_true', help='Use DINO joint chunks, without object estimates')
    parser.add_argument('--stream', metavar='METHOD', help='Detector-free streaming DINO residual checkpoint')
    parser.add_argument('--relief-mm', type=float, default=0., help='Bounded thumb-driven wrist compliance')
    parser.add_argument('--wrist-observer', metavar='PATH', help='Use learned finger-compression estimator')
    parser.add_argument('--output', help='Store telemetry in this .npz file before scoring')
    parser.add_argument('--guard-grip', action='store_true',
                        help='Refuse a simulated trial after sustained abnormal finger compression')
    args = parser.parse_args()
    if args.guard_grip and (not (args.dino or args.stream) or not args.output or not args.output.endswith('.npz')):
        parser.error('--guard-grip requires --dino or --stream and a new --output FILE.npz')
    if args.dino or args.stream:
        if args.feedback or args.gated or (args.dino and args.stream):
            parser.error('Choose one detector-free actor without pose estimation or PPO feedback')
        if args.stream:
            from coforobo.policies.run_stream import create_actor
            policy = create_actor(args.stream)
        else:
            from coforobo.perception.dino_chunks import DinoChunks
            policy = DinoChunks()
    else:
        policy = MotorPolicy(OUT / 'policy/motor_bc.npz')
    cfg = configure(policy, args.scene, args.relief_mm, args.wrist_observer)
    env = ManagerBasedRlEnv(cfg=cfg, device='cpu')
    try:
        from coforobo.perception.eye_feedback import Feedback
        feedback = (Feedback(OUT / 'feedback/feedback.npz', gated=args.gated)
                    if args.feedback or args.gated else None)
        with head_sensor(env, args.scene, feedback is not None) as camera:
            disturbance = [1580., -7.875, 7.875] if args.push else args.wrench
            run(env, policy, camera, 28. if args.full else 6.7, feedback, disturbance,
                args.dino or bool(args.stream), args.output, args.stream, args.scene, args.guard_grip)
    finally:
        env.close()
