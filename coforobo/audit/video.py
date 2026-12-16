"""Replay visualization and encoding (H.264/MP4 or VP9/WebM via PyAV)."""


from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image

FPS = 25
NEAR, FAR = .2, 1.2  # metres, fixed across frames and demos


def depth_rgb(depth: np.ndarray) -> np.ndarray:
    """Colour a metric MuJoCo depth buffer for display only. Hotter is closer."""
    valid = np.isfinite(depth) & (depth > 0)
    t = (FAR - np.where(valid, depth, FAR)) / (FAR - NEAR)
    indices = np.rint(255 * t.clip(0, 1)).astype(np.uint8)
    rgb = cv2.applyColorMap(indices, cv2.COLORMAP_TURBO)[:, :, ::-1]
    rgb[~valid] = 0
    return rgb


def encode(output: Path, frames: Iterable[Image.Image], *, fps: int = FPS) -> None:
    webm = output.suffix == '.webm'
    temporary = output.with_suffix('.partial' + output.suffix)
    with av.open(str(temporary), 'w') as movie:
        stream = movie.add_stream('libvpx-vp9' if webm else 'libx264', rate=fps)
        codec = stream.codec_context
        if webm:
            codec.thread_count = 4
            codec.bit_rate = 0
            codec.options = {'crf': '27', 'cpu-used': '4', 'row-mt': '1', 'tile-columns': '2'}
        else:
            codec.thread_count = 2
            codec.options = {'crf': '17', 'preset': 'fast'}
        for i, frame in enumerate(frames):
            if i == 0:
                codec.width, codec.height = frame.size
                codec.pix_fmt = 'yuv420p'
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format='rgb24')))
        movie.mux(stream.encode())
    temporary.replace(output)
    print(output)
