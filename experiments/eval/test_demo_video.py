"""Replay alignment checks without a renderer or a local episode."""
from unittest import TestCase

import numpy as np

from coforobo.env.press_cell import DOSE
from experiments.eval.cafe_scene import CYCLE_FPS, cycle_camera, transfer, travel_fraction
from experiments.eval.demo_video import dose_window, dosing_surface


class HolderTransfer(TestCase):
    def test_single_glide_to_fork(self):
        start = np.array([.387, .039, 1.069])
        dock = np.array([.416, .262, 1.187])
        distances, path = transfer(start, dock)
        times = np.arange(1.6, 5.2, 1/CYCLE_FPS)
        progress = [travel_fraction(t) for t in times]
        xyz = np.column_stack([np.interp(progress, distances, axis) for axis in path.T])
        np.testing.assert_allclose(xyz[[0, -1]], [start, dock])
        self.assertTrue((np.diff(xyz[:, 1]) >= 0).all())
        self.assertTrue((xyz[xyz[:, 1] > .20, 2] >= dock[2]-1e-10).all())
        speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1)*CYCLE_FPS
        cruise = speed[(times[:-1] > 2.45) & (times[:-1] < 4.25)]
        self.assertGreater(cruise.min(), .99*speed.max())
        cameras = [np.hstack(cycle_camera(t)) for t in times]
        self.assertTrue(np.allclose(cameras, cameras[0]))


class DosingReplay(TestCase):
    def test_window_uses_pre_step_dose(self):
        dose = np.clip((np.arange(6000)-999)/3500, 0., 1.)
        start, grams = dose_window(dose)
        self.assertEqual(start, 400)
        self.assertEqual(grams[1000-start], 0.)
        self.assertAlmostEqual(grams[2750-start], DOSE*500)
        self.assertEqual(grams[4500-start], DOSE*1000)
        self.assertEqual(start+len(grams), 5500)

    def test_no_dosing_panel_for_constant_fill(self):
        for fill in (0., .5, 1.):
            self.assertEqual(dose_window(np.full(1000, fill))[1].size, 0)

    def test_columns_only_rise_with_dose_between_snapshots(self):
        dose = np.clip((np.arange(201)-49)/100, 0., 1.)
        fields = np.array([[0., 0.], [1., 2.], [2., 4.]])
        for ms, level in [(40, 0.), (50, 0.), (75, .5), (100, 1.), (150, 2.), (200, 2.)]:
            np.testing.assert_allclose(dosing_surface(fields, dose, ms), [level, 2*level])
