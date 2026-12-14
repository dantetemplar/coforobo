"""Render the real DK1 clip alongside kinematic robot playback."""
import argparse
import time

import av
import cv2
import mujoco as mj
import numpy as np

import coforobo.render.grind_video as grind_video
from coforobo.world.cycle_scene import CYCLE_SCENE, ROLLOUT

from coforobo.world.retarget import SCENE, TRAJECTORY
from coforobo.world.robot import OUT, RISE, ROBOT
from coforobo.world.track import images


def camera(cam):
    h2 = ROBOT == "h2"
    cam.lookat[:] = [.285, .11, RISE + (1.063 if h2 else .958)]
    cam.distance = 1.34 if h2 else 1.12
    cam.azimuth = 302
    cam.elevation = -31


def view(model, data, traj):
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        camera(viewer.cam)
        start = time.monotonic()
        cycle = "dose" in traj
        fps = 1 / traj["dt"] if cycle else traj["fps"]
        while viewer.is_running():
            i = int((time.monotonic() - start) * fps)
            n = len(traj["qpos"])
            i = min(i, n - 1) if cycle else i % n
            with viewer.lock():
                data.qpos[:] = traj["qpos"][i]
                if cycle:
                    grind_video.decorate(model, traj, i)
                mj.mj_forward(model, data)
            viewer.sync()
            time.sleep(.01)


def panel(photo, sim, traj, i):
    accent = (85, 211, 255)
    white = (246, 245, 237)
    frame = np.full((624, 1280, 3), (30, 25, 21), dtype=np.uint8)
    crop = cv2.resize(photo[48:432, :384], (512, 512))
    path = np.rint((traj["uv"][:i+1] - [0, 48]) * (512 / 384)).astype(np.int32)
    cv2.polylines(crop, [path], False, accent, 2, cv2.LINE_AA)
    cv2.circle(crop, path[-1], 29, accent, 2, cv2.LINE_AA)
    frame[56:568, :512] = crop
    frame[56:568, 512:] = sim[:, :, ::-1]

    def label(x, y, text, color=white):
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, .62, color, 1, cv2.LINE_AA)

    label(22, 36, "01   DK1  /  CAMERA 0")
    label(534, 36, f"02   UNITREE {ROBOT.upper()}  /  MUJOCO")
    label(1000, 36, "KINEMATIC REPLAY   3x", accent)
    label(22, 603, f"EP 000     FRAME {traj['frame'][i]:04d}")
    label(534, 603, "Portafilter to grinder   /   Left hand")
    label(1130, 603, f"{i / traj['fps']:05.2f} s", accent)
    frame[-4:, :round(1280 * (i + 1) / len(traj["frame"]))] = accent
    return frame


def equipment_photo(model):
    data = mj.MjData(model)
    data.qpos[0] = -3  # keep robot out of the product shot
    mj.mj_forward(model, data)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 344, -18, 1.04
    cam.lookat[:] = [.51, -.008, .985 + RISE]
    with mj.Renderer(model, height=580, width=960) as renderer:
        renderer.update_scene(data, camera=cam)
        cv2.imwrite(str(OUT / "cycle/equipment.jpg"), renderer.render()[:, :, ::-1])


def render(model, data, traj):
    equipment_photo(model)
    cam = mj.MjvCamera()
    camera(cam)
    movie = OUT / "cycle/comparison.mp4"
    with mj.Renderer(model, height=512, width=768) as renderer, av.open(str(movie), "w") as output:
        stream = output.add_stream("libx264", rate=int(traj["fps"]))
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 1280, 624, "yuv420p"
        codec.options = {"crf": "18", "preset": "fast"}
        for i, photo in enumerate(images(traj["frame"])):
            if i % 3:
                continue
            data.qpos[:] = traj["qpos"][i]
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            pair = panel(photo, renderer.render(), traj, i)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(pair, format="bgr24")))
        output.mux(stream.encode())
    cv2.imwrite(str(OUT / "cycle/finish.jpg"), pair)
    print(movie)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="Open live 3D viewer instead of encoding MP4")
    parser.add_argument("--eyes", action="store_true", help="Render side-by-side RGB from the stereo head")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pickup", nargs="?", const="teacher",
                      choices=("teacher", "wbc", "lift", "vision", "retry", "vision-warp", "policy", "feedback", "dino"),
                      help="Replay a free-tool pickup, camera-guided demo, or recovery trial")
    mode.add_argument("--grind", action="store_true", help="Show the fixed-base teacher cycle")
    mode.add_argument("--wbc", action="store_true", help="Show the WBC-Mjlab rollout")
    mode.add_argument("--bc", metavar="CLIP", choices=[p.stem[3:] for p in (OUT/"bc").glob("bc_*.npz")],
                      help="Replay learned arm corrections on the specified WBC clip")
    args = parser.parse_args()
    if args.pickup:
        from coforobo.world.pickup import ROLLOUT as pickup_log, SCENE as pickup_scene
        scene, log, video = pickup_scene, pickup_log, grind_video.render
        if args.pickup != "teacher":
            paths = {
                "wbc": OUT/'wbc'/'wbc_pickup.npz',
                "lift": OUT/'wbc'/'wbc_lift.npz',
                "vision-warp": OUT/'wbc'/'wbc_vision_lift.npz',
                "feedback": OUT/'feedback'/'feedback_run.npz',
                "dino": OUT/'dino_run.npz',
                "vision": OUT/'vision'/'vision.npz',
                "retry": OUT/'retry'/'retry.npz',
                "policy": OUT/'policy'/'policy.npz',
            }
            log = paths[args.pickup]
    elif args.wbc or args.bc:
        if ROBOT != "h2":
            parser.error("The WBC task requires H2")
        name = f"bc_{args.bc}" if args.bc else "wbc_rollout"
        scene, log, video = OUT / "wbc/wbc_replay.xml", OUT / f"{name}.npz", grind_video.render
    elif args.grind:
        scene, log, video = CYCLE_SCENE, ROLLOUT, grind_video.render
    else:
        scene, log, video = SCENE, TRAJECTORY, render
    if args.eyes:
        if args.pickup not in ("vision", "retry", "policy", "feedback", "dino") or args.view:
            parser.error("--eyes expects --pickup vision, retry, policy, feedback or dino, without --view")
        video = grind_video.render_eyes
    model = mj.MjModel.from_xml_path(str(scene))
    with np.load(log) as archive:
        if "grinder_xy" in archive:
            model.body("grinder").pos[:2] += archive["grinder_xy"]
        traj = dict(archive)
        if args.pickup == "vision-warp":
            traj["controller"] = "vision"
        (view if args.view else video)(model, mj.MjData(model), traj)
