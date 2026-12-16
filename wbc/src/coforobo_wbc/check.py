"""Check registration, indexing and a live rollout through WBC's motion command."""
import argparse
import os
from dataclasses import asdict

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from . import CLIP, FPS, OUT, TASK
from .baseline import Baseline
from .clone import Clone
from .compat import (
    action_dim,
    action_scale,
    action_target_names,
    motion_command,
    motion_time_steps,
    reward_term,
    sim_model,
    sim_qpos,
    step_dt,
    tracked_joint_pos,
)
from .library import directory, offset
from .task import readings


def load_policy(env, checkpoint):
    agent = load_rl_cfg(TASK)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(wrapper, asdict(agent), device=env.device)
    runner.load(checkpoint, load_cfg={"actor": True}, strict=True, map_location=env.device)
    return runner.get_inference_policy(device=env.device)


@torch.no_grad()
def evaluate(env, clip, cycle, steps, clone=False, name="grind", checkpoint=None):
    policy = load_policy(env, checkpoint) if checkpoint else None
    obs, _ = env.reset(seed=42)
    robot = env.scene["robot"]
    station = env.scene["station"]
    target = station.data.site_pos_w[0, station.site_names.index("dose_target")]
    actual = (target - env.scene.env_origins[0]).cpu().numpy()
    xy = np.array(offset(name))
    np.testing.assert_allclose(actual[:2], np.array([.416, .265]) + xy, atol=1e-6)
    command = motion_command(env)
    np.testing.assert_array_equal(robot.joint_names, clip["joint_names"])
    np.testing.assert_array_equal(robot.body_names, clip["body_names"])
    np.testing.assert_array_equal(action_target_names(env), robot.joint_names)
    np.testing.assert_allclose(step_dt(env), 1 / FPS)
    print({k: tuple(x.shape) for k, x in obs.items()}, flush=True)
    actions = torch.zeros((1, action_dim(env)), device=env.device)
    if cycle:
        monitor = reward_term(env)
        if policy is None:
            controller = (Clone if clone else Baseline)(sim_model(env), clip)
        steps = len(clip["joint_pos"]) - 1
    basket = robot.body_names.index("basket")
    log = []
    for i in range(steps):
        if motion_time_steps(command).item() != i:
            raise RuntimeError(f"Reference discontinuity at step {i}")
        if policy is not None:
            actions = policy(obs)
        elif cycle:
            setpoint = controller.targets(sim_qpos(env)[0].cpu().numpy(), i)
            desired = torch.as_tensor(setpoint, device=env.device, dtype=torch.float32)
            actions = (desired - tracked_joint_pos(command)) / action_scale(env)
        obs, reward, terminated, truncated, _ = env.step(actions)
        if not (torch.isfinite(reward).all() and all(torch.isfinite(x).all() for x in obs.values())):
            raise RuntimeError(f"Non-finite result at step {i}")
        if (terminated | truncated).any():
            raise RuntimeError(f"Episode ended at step {i}")
        if cycle:
            xyz = robot.data.body_link_pos_w[0, basket].cpu().numpy().copy()
            travel, fork, pad = (x.item() for x in readings(env))
            fill = monitor.fill.item() / monitor.duration
            if i % FPS == 0:
                print(f"{i / FPS:4.1f}s | {clip['phase'][i]:10} | fork {fork:5.2f} N | "
                      f"stroke {1000 * travel:5.2f} mm | dose {fill:.0%}", flush=True)
            log.append((xyz, travel, fork, pad, fill, sim_qpos(env)[0].cpu().numpy().copy(),
                        actions[0].cpu().numpy().copy()))
    print(f"{TASK}: {steps} steps, {actions.shape[-1]} actions, last reward={reward.item():.4f}")
    if cycle:
        xyz, stroke, fork, pad, dose, qpos, actions = map(np.array, zip(*log))
        spread = np.ptp(xyz[-round(1.5 * FPS):], axis=0).max()
        print(f"Peak travel {stroke.max()*1000:.2f} mm, peak forces {fork.max():.2f}/{pad.max():.2f} N, "
              f"final hold variation {spread*1000:.2f} mm, held {monitor.hold.item() / FPS:.2f} s")
        if monitor.hold.item() < round(1.5 * FPS) or spread > .006:
            raise RuntimeError("Cycle did not deliver a full dose and stable hold above the mat")
        stem = "ppo" if checkpoint else ("bc" if clone else "wbc")
        folder = OUT / ("bc" if stem == "bc" else "wbc")
        folder.mkdir(exist_ok=True)
        dest = folder / (f"{stem}_rollout.npz" if name == "grind" else f"{stem}_{name}.npz")
        np.savez_compressed(dest, qpos=qpos, actions=actions, basket_xyz=xyz,
                            clip=name, controller=stem, grinder_xy=xy,
                            travel=stroke, fork_n=fork, pad_n=pad, phase=clip["phase"][:steps],
                            dt=step_dt(env), dose=dose)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=os.environ.get("COFOROBO_DEVICE", "cuda:0"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cycle", action="store_true")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--clone", action="store_true", help="Use the fitted arm policy instead of IK")
    policy.add_argument("--checkpoint", help="Evaluate a trusted native PPO checkpoint instead of IK")
    parser.add_argument("--held-out", choices=sorted(p.stem for p in directory("test").glob("dk1_*.npz")))
    args = parser.parse_args()
    path = directory("test") / (args.held_out + ".npz") if args.held_out else CLIP
    if not path.exists():
        parser.error("Prepare the demonstration library first")
    cfg = load_env_cfg(TASK, play=True)
    cfg.commands["motion"].motion_file = str(path)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        with np.load(path) as archive:
            evaluate(env, dict(archive), args.cycle or args.clone or bool(args.checkpoint),
                     args.steps, args.clone, path.stem, args.checkpoint)
    finally:
        env.close()
