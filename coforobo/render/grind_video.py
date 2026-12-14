"""Render recorded dynamics with head view, task detail and finger contacts."""
import av
import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from coforobo.world.robot import OUT
from coforobo.render.video_layout import (GOLD, HEIGHT, PANEL, SIDE, WIDTH, compose, inset_box, label,
                          paste_stereo, replay_renderer)
from coforobo.render.video_layout import shot as shot  # also used by guard_card


def decorate(model, traj, i):
    # The dose is a scalar, not simulated particles. Only visual geoms change.
    fill = traj["dose"][i]
    model.geom("grounds").rgba[3] = min(1., fill * 2)
    model.geom("cap").rgba[:3] = (.15, .95, .53) if 0 < fill < 1 else (1., .42, .055)


def stereo_panel(traj, i, height):
    """Older tracking logs retained full RGB only at the initial scan."""
    pair = traj['rgb']
    if pair.ndim == 5:
        attempt = int(np.any(traj['phase'][:i] == 'retry_park'))
        pair = pair[attempt]
    image = Image.new('RGB', (SIDE, height), PANEL)
    draw = ImageDraw.Draw(image)
    tracking = 'tracking_ms' in traj
    label(draw, 22, 31, 'Initial stereo' if tracking else 'Recorded stereo', 20, bold=True)
    paste_stereo(image, pair, 58, height-58)
    if tracking and traj['push'][0] <= i < traj['push'][0]+600:
        label(draw, 22, height-32, 'Portafilter displaced', 18, GOLD, True)
    return image


def dino_panels(traj):
    """PCA colors of actual patch embeddings, not masks or attention weights."""
    from coforobo.perception.dino_encoder import Dino, crop
    import torch
    torch.set_num_threads(2)
    patches = np.stack([crop(a) for a in traj['rgb'][:4]])
    tokens = Dino()(patches)[:, -1].numpy().reshape(-1, 384)
    tokens -= tokens.mean(0)
    axes = np.linalg.svd(tokens, full_matrices=False)[2][:3]
    features = tokens @ axes.T
    lo, hi = np.percentile(features, [1, 99], axis=0)
    colors = np.clip((features-lo)/(hi-lo)*255, 0, 255).astype(np.uint8)
    panels = []
    for i, representation in enumerate(colors.reshape(-1, 2, 10, 12, 3)):
        image = Image.new('RGB', (SIDE, 444), PANEL)
        draw = ImageDraw.Draw(image)
        label(draw, 22, 26, f'H2 stereo  /  observation {i+1:02d}', 18, bold=True)
        paste_stereo(image, traj['rgb'][i], 47, 253)
        label(draw, 22, 275, 'DINOv2  /  patch features (PCA)', 16)
        for left, feats in zip((SIDE//2-174, SIDE//2+6), representation, strict=True):
            image.paste(Image.fromarray(feats).resize((168, 140), Image.Resampling.NEAREST), (left, 294))
        panels.append(image)
    return panels


def panel(renderer, data, traj, i):
    phase = traj['phase'][i]
    ms = round(1000 * i * float(traj['dt']))

    def event(_ms, height):
        if 'dino_panels' in traj and phase in ('align', 'approach'):
            detail = traj['dino_panels'][i // int(traj['chunk_ms'])]
            return ImageOps.pad(detail, (SIDE, height), color=PANEL)
        if 'rgb' in traj and (phase == 'align' or ('tracking_ms' in traj and phase == 'approach')):
            return stereo_panel(traj, i, height)
        return None

    return np.asarray(compose(renderer, data, traj, i, ms, event=event))


def media(name):
    folder = next((f for f in ('wbc','pickup','policy','feedback','dino','vision','retry','live','bc')
                   if name.startswith(f)), 'cycle')
    path = OUT / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def render(model, data, traj):
    prefix = "wbc_" if "actions" in traj else ""
    if traj.get("controller") == "bc":
        prefix = f"bc_{traj['clip']}_"
    if traj.get('controller') == 'dino':
        traj['dino_panels'] = dino_panels(traj)
    if traj.get("controller") in ("vision", "retry", "policy", "feedback", "dino"):
        prefix += f"{traj['controller']}_"
    if "grip_n" in traj:
        prefix += "pickup_" if "push" in traj["phase"] else "lift_"
    movie = media(f"{prefix}grind.mp4")
    fps = 25
    with replay_renderer(model) as renderer, av.open(str(movie), "w") as output:
        stream = output.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        codec.options = {"crf": "18", "preset": "fast"}
        peak = -np.inf
        pressed = None
        snapshots = {}
        stride = round(1 / (fps * float(traj["dt"])))
        for i in range(0, len(traj["qpos"]), stride):
            data.qpos[:] = traj["qpos"][i]
            decorate(model, traj, i)
            mj.mj_forward(model, data)
            frame = panel(renderer, data, traj, i)
            if "grip_n" in traj:
                phase = traj["phase"][i]
                start = phase == "align" if "views" in traj or "dino_panels" in traj else i == 0
                if phase in ("grasp", "pickup") or start:
                    snapshots["raised" if phase == "pickup" else phase] = frame
            if traj["phase"][i] == "push" and traj["travel"][i] > peak:
                peak = traj["travel"][i]
                pressed = frame
            output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        output.mux(stream.encode())
    for phase, image in snapshots.items():
        cv2.imwrite(str(media(f"{prefix}{phase}.jpg")), image[:, :, ::-1])
    if len(snapshots) == 3:
        # A compact before / grip / lift comparison from the same camera.
        left, top, right, bottom = inset_box(HEIGHT)
        sequence = np.hstack([image[top:bottom, left:right] for image in snapshots.values()])
        cv2.imwrite(str(media(f"{prefix}sequence.jpg")), sequence[:, :, ::-1])
    if pressed is not None:
        cv2.imwrite(str(media(f"{prefix}press.jpg")), pressed[:, :, ::-1])
    cv2.imwrite(str(media(f"{prefix}hold.jpg")), frame[:, :, ::-1])
    print(movie)


def render_eyes(model, data, traj):
    """Regenerate synchronized, unannotated left|right video from recorded poses."""
    from coforobo.perception.head_camera import COLS, ROWS, capture

    movie = media(f"{traj['controller']}_eyes.mp4")
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer, av.open(str(movie), "w") as output:
        stream = output.add_stream("libx264", rate=25)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = COLS * 2, ROWS, "yuv420p"
        codec.options = {"crf": "16", "preset": "fast"}
        stride = round(1 / (25 * float(traj["dt"])))
        for i in range(0, len(traj["qpos"]), stride):
            data.qpos[:] = traj["qpos"][i]
            decorate(model, traj, i)
            mj.mj_forward(model, data)
            frame = np.hstack(capture(renderer, data).rgb)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        output.mux(stream.encode())
    print(movie)
