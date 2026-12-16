"""Unit tests for the bare-student causal dataset schema."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.probes.bare_student import CHANNELS, StudentEpisode, _encode_rgb


class BareStudentSchema(unittest.TestCase):
    def test_causal_sample_has_only_student_fields(self) -> None:
        n, frames = 241, 3
        desired = np.arange(n, dtype=np.float32)[:, None] * np.ones((1, 45), np.float32)
        channels = {}
        for k in CHANNELS:
            if k == 'imu':
                a = np.zeros((n, 2, 10), np.float32)
                a[:, :, 0] = 1.
            elif k == 'touch':
                a = np.zeros((n, 2, 33), np.float32)
            elif k == 'q':
                a = desired.copy()
            else:
                a = np.zeros((n, 45), np.float32)
            channels[k] = a
        rgb = np.zeros((8, 8, 3), np.uint8)
        rgb[..., 0] = 120
        jpeg = _encode_rgb(rgb)
        offset = np.arange(frames + 1, dtype=np.int64) * len(jpeg)
        depth = np.zeros((frames, 8, 8), np.uint16)
        depth[:, 2:5, 2:5] = 500
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.npz'
            np.savez(path, **channels, desired=desired,
                     rgb_jpeg=np.tile(np.frombuffer(jpeg, np.uint8), frames),
                     rgb_offset=offset, depth_mm=depth,
                     frame_tick=np.arange(frames, dtype=np.int32) * 100,
                     lag=np.int64(5), rgb_lag=np.int64(20), dt=np.float32(0.001))
            ep = StudentEpisode(path)
            self.assertEqual(len(ep), 3)
            x, y, mask = ep.sample(1)
            self.assertEqual(set(x), {'rgb', 'depth', 'depth_valid', 'sensors', 'previous'})
            self.assertEqual(x['rgb'].shape, (8, 8, 3))
            self.assertEqual(x['depth'].shape, (8, 8))
            self.assertTrue(x['depth_valid'][2, 2])
            self.assertFalse(x['depth_valid'][0, 0])
            self.assertTrue(np.isnan(x['depth'][0, 0]))
            self.assertEqual(x['sensors'].shape, (10, 221))
            self.assertEqual(x['previous'][0], 119.)
            # history times: 120-5 - [90..0] -> 115 down to 25
            self.assertEqual(float(x['sensors'][-1, 0]), 115.)
            self.assertEqual(float(x['sensors'][0, 0]), 25.)
            self.assertEqual(int(mask.sum()), 7)
            self.assertEqual(float(y[0, 0]), 120.)
            with self.assertRaises(IndexError):
                ep.sample(-1)
            with self.assertRaises(IndexError):
                ep.sample(3)


if __name__ == '__main__':
    unittest.main()
