"""Small video encoding helper (H.264 via PyAV)."""


from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import av
import numpy as np
from PIL import Image

FPS = 25


def encode(output: Path, frames: Iterable[Image.Image]) -> None:
    temporary = output.with_suffix('.partial.mp4')
    with av.open(str(temporary), 'w') as movie:
        stream = movie.add_stream('libx264', rate=FPS)
        codec = stream.codec_context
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
