"""Tests for the teacher/student boundary without any experiment checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from coforobo.dataset import Episode, pack
from coforobo.env.cell_env import Environment


class StudentInterface(unittest.TestCase):
    def test_no_privileged_channels_or_future_actions(self) -> None:
        rng = np.random.default_rng(42)
        rgb = np.zeros((2, 448, 544, 3), dtype=np.uint8)
        rgb[0, :, :, 0] = 170
        rgb[1, :, :, 2] = 190
        frame = pack(rgb, 0., rng)
        n = 235
        ticks = np.arange(n, dtype='f')[:, None]
        sequence = np.broadcast_to(ticks, (n, 45))
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)/'data.npz'
            np.savez(p, q=sequence, dq=sequence, tau=sequence, desired=sequence+1,
                     imu=np.zeros((n, 2, 10)), touch=np.zeros((n, 2, 33)), lag=5, rgb_lag=30,
                     jpeg=np.tile(frame, 3), offset=np.arange(4)*len(frame))
            record = Episode(p)
            self.assertEqual(len(record), 3)
            x, y, mask = record.sample(1)
            self.assertEqual(set(x), {'previous', 'sensors', 'rgb'})
            np.testing.assert_array_equal(x['sensors'][:, 0], np.arange(35, 126, 10))
            self.assertEqual(x['sensors'].shape, (10, 221))
            self.assertGreater(x['rgb'][0, 0, 0, 0], 165)
            self.assertGreater(x['rgb'][1, 0, 0, 2], 185)
            np.testing.assert_array_equal(x['previous'], 130)
            np.testing.assert_array_equal(y[mask, 0], np.arange(131, 235, 20))
            self.assertEqual(record.sample(2)[2].sum(), 1)
            with self.assertRaises(IndexError):
                record.sample(-1)

    def test_delayed_eyes_and_slew(self) -> None:
        with Environment(73532) as env:
            o = env.observe()
            self.assertIsNone(o['rgb'])
            sensors = o['sensors']
            previous = o['previous']
            assert sensors is not None and previous is not None
            self.assertEqual(sensors.shape, (10, 221))
            with self.assertRaises(ValueError):
                env.step(previous+.1)
            with self.assertRaises(ValueError):
                env.step(np.full(45, np.nan))
            self.assertEqual(env.evaluate()['samples'], 0)
            lag = env._cell.domain.rgb_lag_ms
            self.assertIsNone(env.step(np.tile(previous, (lag-1, 1)))['rgb'])
            rgb = env.step(previous)['rgb']
            assert rgb is not None
            self.assertEqual(rgb.shape, (2, 448, 544, 3))
            self.assertFalse(env.evaluate()['task_success'])
            self.assertEqual(env.evaluate()['samples'], lag)
            self.assertIsNone(env.failure)
