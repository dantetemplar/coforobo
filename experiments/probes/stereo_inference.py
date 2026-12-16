"""Lossless h2-rgbd-1 transport. One stereo pair per Modal input, not per RPC batch."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

APP = 'coforobo-las2-h-v1'
SHAPE = (448, 736, 3)  # matching grid, including left margin
PAIR_BYTES = 2 * int(np.prod(SHAPE))  # below Modal's 2 MiB inline limit


def consistent_disparity(las2_run, left, right):
    if hasattr(las2_run, 'stereo'):
        return las2_run.stereo(left, right)
    dl = np.asarray(las2_run(left, right), dtype=np.float32)
    dr = np.asarray(las2_run(right[:, :, ::-1, :].copy(), left[:, :, ::-1, :].copy()), dtype=np.float32)
    dr = dr[:, :, ::-1]
    if dl.ndim != 3 or dl.shape != left.shape[:3] or dr.shape != dl.shape:
        raise ValueError(f'LAS2 batch shape {dl.shape} does not match {left.shape[:3]}')
    w = dl.shape[2]
    xs = np.arange(w)[None, None, :] - np.rint(np.maximum(dl, 0)).astype(int)
    back = np.take_along_axis(dr, xs.clip(0, w - 1), axis=2)
    valid = (dl > 0) & (xs >= 0) & (np.abs(dl - back) <= 1.)
    return np.where(valid, dl, 0.).astype(np.float32), valid


def pack(left, right):
    if any(x.dtype != np.uint8 or x.shape != SHAPE for x in (left, right)):
        raise ValueError(f'Expected two uint8 RGB images of shape {SHAPE}')
    return left.tobytes() + right.tobytes()


def infer_requests(requests, las):
    # Reject malformed inputs individually, not every pipeline sharing this batch.
    indices = [i for i, x in enumerate(requests) if isinstance(x, bytes) and len(x) == PAIR_BYTES]
    results = [b''] * len(requests)
    if indices:
        pairs = np.stack([np.frombuffer(requests[i], np.uint8).reshape(2, *SHAPE) for i in indices])
        d, _ = consistent_disparity(las, pairs[:, 0], pairs[:, 1])
        for i, disp in zip(indices, d):
            results[i] = disp.astype('<f4', copy=False).tobytes()
    return results


def unpack(data):
    if not data:
        raise ValueError('LAS2 rejected a malformed stereo pair')
    return np.frombuffer(data, '<f4').reshape(SHAPE[:2])


def shared_las2():
    import modal
    return modal.Function.from_name(APP, 'disparity')


def depth_batches(batches, las, *, shared=False):
    """Ordered results with bounded RPCs in flight, even for long episodes."""
    if not shared:
        for left, right in batches:
            yield left, *consistent_disparity(las, left, right)
        return
    with ThreadPoolExecutor(max_workers=12) as pool:
        pending = deque()

        def resolve():
            left, calls = pending.popleft()
            d = np.stack([unpack(f.result()) for f in calls])
            return left, d, d > 0

        for left, right in batches:
            calls = [pool.submit(las.remote, pack(a, b)) for a, b in zip(left, right, strict=True)]
            pending.append((left, calls))
            if len(pending) >= 3:
                yield resolve()
        while pending:
            yield resolve()
