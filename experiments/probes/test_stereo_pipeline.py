"""CPU-only checks of streaming, thread ownership and dynamic-batch transport."""
import threading
import unittest
from unittest.mock import patch

import numpy as np

from experiments.probes.bare_student import stereo_batches
from experiments.probes.stereo_inference import (
    PAIR_BYTES,
    SHAPE,
    depth_batches,
    infer_requests,
    pack,
    unpack,
)


class StereoPipelineTests(unittest.TestCase):
    def test_order_and_cleanup(self):
        closed = []

        class Eyes:
            def __init__(self, model, geometry):
                self.owner = threading.get_ident()

            def close(self):
                closed.append(self.owner == threading.get_ident())

        def render(eyes, index):
            self.assertEqual(eyes.owner, threading.get_ident())
            return np.array([index, -index])

        with patch('experiments.probes.bare_student.s.Eyes', Eyes):
            with stereo_batches(None, None, render, 11, 3, 4) as batches:
                left, right = zip(*batches)
                self.assertEqual(list(map(len, left)), [4, 4, 3])
                np.testing.assert_array_equal(np.concatenate(left), np.arange(11))
                np.testing.assert_array_equal(np.concatenate(right), -np.arange(11))
            with self.assertRaisesRegex(RuntimeError, 'render failure'):
                def fail(eyes, i):
                    raise RuntimeError('render failure')
                with stereo_batches(None, None, fail, 4, 2, 2) as batches:
                    next(batches)
        self.assertEqual(closed, [True]*5)

    def test_mixed_requests_and_mask(self):
        calls = []

        def las(a, b):
            calls.append(len(a))
            return a[..., 0].astype('f')

        def pair(value):
            x = np.full(SHAPE, value, dtype=np.uint8)
            return pack(x, x)

        self.assertLess(PAIR_BYTES+1024, 2**21)
        a, bad, b = infer_requests([pair(3), b'bad', pair(5)], las)
        self.assertEqual(calls, [2, 2])
        with self.assertRaises(ValueError):
            unpack(bad)
        for value, data in [(3, a), (5, b)]:
            d = unpack(data)
            self.assertFalse(d[:, :value].any())
            self.assertTrue((d[:, value:] == value).all())

    def test_remote_preserves_input_order_and_tail(self):
        class Remote:
            @staticmethod
            def remote(data):
                return np.full(SHAPE[:2], data[0], '<f4').tobytes()

        def batches():
            for i in range(5):
                left = np.full((1, *SHAPE), i, np.uint8)
                yield left, left

        for i, (left, d, valid) in enumerate(depth_batches(batches(), Remote(), shared=True)):
            self.assertEqual(int(left[0, 0, 0, 0]), i)
            self.assertTrue((d == i).all())
            np.testing.assert_array_equal(valid, d > 0)
        self.assertEqual(i, 4)
