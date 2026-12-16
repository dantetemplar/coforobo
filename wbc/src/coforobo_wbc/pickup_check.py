"""Transfer motor targets to the WBC environment; never set the holder pose."""
import argparse
import os

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from . import FPS, OUT, PICK_CLIP, PICK_TASK
from .compat import (
    action_dim,
    action_scale,
    action_target_names,
    motion_command,
    reward_term,
    sim_qpos,
    step_dt,
    tracked_joint_pos,
)
from .task import grip_loads, load, readings


@torch.no_grad()
def evaluate(env, full, source="pickup", clip_path=PICK_CLIP):
    env.reset(seed=42)
    robot = env.scene["robot"]
    holder = env.scene["holder"]
    command = motion_command(env)
    monitor = reward_term(env)
    with np.load(clip_path) as clip:
        np.testing.assert_array_equal(robot.joint_names, clip["joint_names"])
        phases = clip["phase"]
    source_dir = {"pickup": "pickup", "vision": "vision", "retry": "retry"}[source]
    with np.load(OUT / source_dir / f"{source}.npz") as teacher:
        # One residual action per 20 ms. Average the high-rate position
        # setpoints, not the measured poses. The station and tool are passive.
        stride = round(step_dt(env) / float(teacher["dt"]))
        n = len(phases) - 1 if full else np.flatnonzero(phases == "insert")[0]
        ref = teacher["ctrl"][:n*stride].reshape(n, stride, -1).mean(1)
    np.testing.assert_array_equal(action_target_names(env), robot.joint_names)
    np.testing.assert_allclose(step_dt(env), 1 / FPS)
    assert ref.shape[1] == action_dim(env) == 45
    initial = holder.data.body_link_pos_w[0, 0].clone()
    log = []
    for i, target in enumerate(torch.as_tensor(ref, device=env.device, dtype=torch.float32)):
        action = (target - tracked_joint_pos(command)) / action_scale(env)
        _, reward, terminated, truncated, _ = env.step(action)
        if (terminated | truncated).any() or not torch.isfinite(reward).all():
            raise RuntimeError(f"Episode ended early at step {i}")
        xyz = holder.data.body_link_pos_w[0, 0]
        grip = grip_loads(env)[0]
        mat = load(env, "mat_load").item()
        travel, fork, pad = (x.item() for x in readings(env))
        dose = monitor.fill.item() / monitor.duration
        if i % FPS == 0 or i == n - 1 or (log and dose < log[-1][6]):
            print(f"{i/FPS:.2f} {phases[i]} | xyz {xyz.cpu().numpy().round(4)} | "
                  f"grip {grip.sum().item():.1f} N | fork {fork:.2f} N | "
                  f"button {travel*1000:.2f} mm | dose {dose:.0%}", flush=True)
        log.append((xyz.cpu().numpy().copy(), grip.cpu().numpy().copy(), mat, fork, pad, travel,
                    dose, action[0].cpu().numpy().copy(), sim_qpos(env)[0].cpu().numpy().copy()))
    xyz, grip, mat, fork, pad, travel, dose, actions, qpos = map(np.array, zip(*log))
    print(f"Peak load: fork {fork.max():.2f} N, pad {pad.max():.2f} N, "
          f"travel {travel.max()*1000:.2f} mm")
    if fork.max() > 12 or pad.max() > 6 or travel.max() > .008:
        print("WARNING: Warp exceeded the teacher's contact or travel limits; "
              "task completion is not a force-limit check.")
    if not monitor.picked.item() or xyz[-1, 2] - initial[2].item() < .11 or mat[-1] > .1:
        raise RuntimeError("The holder did not clear the mat")
    if full and (monitor.hold.item() < 1.5 * FPS or np.ptp(xyz[-75:], axis=0).max() > .006):
        raise RuntimeError("Incomplete dose or unstable hold")
    prefix = "" if source == "pickup" else source + "_"
    (OUT / "wbc").mkdir(exist_ok=True)
    output = OUT / "wbc" / (f"wbc_{prefix}pickup.npz" if full else f"wbc_{prefix}lift.npz")
    np.savez_compressed(output, qpos=qpos, dt=step_dt(env), actions=actions, phase=phases[:n],
                        basket_xyz=xyz, grip_n=grip, mat_n=mat, fork_n=fork, pad_n=pad,
                        travel=travel, dose=dose)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Continue after lifting")
    parser.add_argument("--device", default=os.environ.get("COFOROBO_DEVICE", "cuda:0"))
    parser.add_argument("--source", choices=("pickup", "vision", "retry"), default="pickup")
    args = parser.parse_args()
    cfg = load_env_cfg(PICK_TASK, play=True)
    path = PICK_CLIP
    if args.source != "pickup":
        # Match the recorded initial conditions once, not the subsequent
        # trajectory. Keep the original pickup library and scene intact.
        import mujoco as mj

        from . import PICK_XML
        from .prepare import convert

        source_dir = {"pickup": "pickup", "vision": "vision", "retry": "retry"}[args.source]
        path = OUT / source_dir / f"{args.source}_reference.npz"
        with np.load(OUT / source_dir / f"{args.source}.npz") as log:
            convert(mj.MjModel.from_xml_path(str(PICK_XML)),
                    mj.MjModel.from_xml_path(str(OUT / "pickup.xml")), log, path)
        with np.load(path) as clip:
            pose = clip["holder_pose"][0]
            holder = cfg.scene.entities["holder"].init_state
            holder.pos, holder.rot = tuple(pose[:3]), tuple(pose[3:])
            cfg.episode_length_s = len(clip["phase"]) / FPS + 1.
        cfg.commands["motion"].motion_file = str(path)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
        evaluate(env, args.full, args.source, path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
