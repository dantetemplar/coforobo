"""Track the basket rim during the left-hand carry, camera 0, episode 0."""


from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d

from coforobo.paths import DATA

STATES = DATA / "states.parquet"
VIDEO = DATA / "camera0.prefix.mp4"

FPS = 30
# Hand-labelled rim centres (frame, u, v) in the original 640 x 480 view.
# Short intervals limit drift as perspective changes and the chute occludes the rim.
ANCHORS = np.array([
    [729, 258, 199], [750, 248, 205], [840, 271, 228], [885, 235, 252],
    [915, 146, 284], [960, 85, 235], [1020, 62, 217], [1140, 45, 170],
    [1230, 30, 168], [1320, 51, 151], [1332, 51, 153],
])


def carry_frames() -> np.ndarray:
    table = pq.read_table(STATES, columns=["observation.state", "frame_index"],
                          filters=[("episode_index", "=", 0)])
    state = np.stack(table["observation.state"].to_numpy())
    # DK1 gripper positions in this recording: ~0.3 open, >0.8 closed.
    left, right = state[:, [6, 13]].T > 0.7
    frames = table["frame_index"].to_numpy()[left & ~right]
    if not np.array_equal(frames, np.arange(ANCHORS[0, 0], ANCHORS[-1, 0] + 1)):
        raise ValueError("Gripper timing does not match the annotated handoff")
    return frames


def images(frames: Sequence[int] | np.ndarray, video: Path = VIDEO) -> Iterator[np.ndarray]:
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != FPS or (stream.codec_context.width, stream.codec_context.height) != (640, 480):
            raise ValueError("Unexpected source camera")
        container.seek(int(frames[0] / FPS / stream.time_base), stream=stream)
        index = 0
        for frame in container.decode(stream):
            frame_time = frame.time
            assert isinstance(frame_time, (int, float))
            number = round(frame_time * FPS)
            if number < frames[index]:
                continue
            if number != frames[index]:
                raise ValueError(f"Missing camera frame {frames[index]}")
            yield frame.to_ndarray(format="bgr24")
            index += 1
            if index == len(frames):
                return
        raise ValueError("Truncated video")


def track(frames: Sequence[int] | np.ndarray, anchors: np.ndarray = ANCHORS,
          video: Path = VIDEO) -> tuple[np.ndarray, np.ndarray]:
    # Track a patch spanning the metal rim, then distribute endpoint drift
    # over each interval. Save the magnitude of each correction for inspection.
    gray = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images(frames, video))
    prev = next(gray)
    points = [anchors[0, 1:]]
    drift = []
    for (a, u, v), (b, end_u, end_v) in zip(anchors, anchors[1:]):
        p = np.array([[u, v]], dtype=np.float32)
        segment = []
        for n in range(a + 1, b + 1):
            curr = next(gray)
            p, ok, _ = cv2.calcOpticalFlowPyrLK(prev, curr, p, None, winSize=(39, 39), maxLevel=2)
            if not ok.item() or not np.isfinite(p).all():
                raise ValueError(f"Lost basket at frame {n}")
            segment.append(p[0])
            prev = curr
        error = [end_u, end_v] - segment[-1]
        drift.append(np.linalg.norm(error))
        points.extend(segment + np.linspace(0, 1, b - a + 1)[1:, None] * error)
    if max(drift) > 15:
        raise ValueError(f"Excessive optical flow drift: {max(drift):.1f} px")
    return gaussian_filter1d(np.array(points), 2, axis=0, mode="nearest"), np.array(drift)
