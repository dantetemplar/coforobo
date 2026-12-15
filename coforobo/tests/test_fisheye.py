"""Unit tests of the H2 fisheye camera model and its actor-side windows."""

from __future__ import annotations

import unittest

import numpy as np

from coforobo.perception import fisheye as fe


class Lens(unittest.TestCase):
    def test_published_field_of_view(self) -> None:
        def angle(u: float, v: float) -> float:
            return np.degrees(np.arccos(np.clip(fe.rays(np.array([u, v]))[2], -1, 1)))
        h = angle(-.5, fe.CENTER[1])+angle(fe.WIDTH-.5, fe.CENTER[1])
        v = angle(fe.CENTER[0], -.5)+angle(fe.CENTER[0], fe.HEIGHT-.5)
        self.assertAlmostEqual(h, fe.SPEC['hfov_deg'], delta=1.)
        self.assertAlmostEqual(v, fe.SPEC['vfov_deg'], delta=1.)
        # 1.53 mm over ~2 um pixels.
        self.assertTrue(1.9 < fe.SPEC['focal_mm']/fe.F*1000 < 2.1)

    def test_round_trip(self) -> None:
        rng = np.random.default_rng(1)
        uv = rng.uniform([0, 0], [fe.WIDTH-1, fe.HEIGHT-1], (500, 2))
        d = fe.rays(uv)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1., atol=1e-12)
        np.testing.assert_allclose(fe.pixels(d), uv, atol=1e-8)
        np.testing.assert_allclose(fe.pixels(d*3.7), uv, atol=1e-8)
        np.testing.assert_allclose(fe.pixels(np.array([0., 0., 1.])), fe.CENTER)

    def test_window_and_binning(self) -> None:
        x0, y0, w, h = fe.ROI
        self.assertEqual((x0 % 2, y0 % 2), (0, 0))
        self.assertTrue(0 <= x0 and x0+w <= fe.WIDTH and 0 <= y0 and y0+h <= fe.HEIGHT)
        self.assertEqual(fe.SHAPE, (144, 176))
        np.testing.assert_allclose(fe.binned(np.array([x0+2, y0+2])), [0, 0])
        np.testing.assert_allclose(fe.binned(np.array([x0+w-3, y0+h-3])), [175, 143])

    def test_pinhole_remap_is_the_fisheye(self) -> None:
        o = fe.Optics()
        self.assertTrue(o.mapx.min() >= 0 and o.mapx.max() <= o.width-1)
        self.assertTrue(o.mapy.min() >= 0 and o.mapy.max() <= o.height-1)
        x0, y0, w, h = fe.ROI
        rng = np.random.default_rng(2)
        for _ in range(50):
            i, j = rng.integers(h), rng.integers(w)
            local = np.array([(o.mapx[i, j]-(o.width-1)/2)/fe.RENDER, (o.mapy[i, j]-(o.height-1)/2)/fe.RENDER, 1.])
            ray = o.R @ local
            np.testing.assert_allclose(ray/np.linalg.norm(ray), fe.rays(np.array([x0+j, y0+i])), atol=2e-6)
        # The render is at least as dense as the sensor everywhere in the window.
        self.assertGreaterEqual(np.abs(np.diff(o.mapx, axis=1)).min(), 1.)
        self.assertGreaterEqual(np.abs(np.diff(o.mapy, axis=0)).min(), 1.)
        np.testing.assert_allclose(o.R.T @ o.R, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(o.local), 1.)


class Sensor(unittest.TestCase):
    def test_flat_field_brightness_and_colour(self) -> None:
        for colour in ([128, 128, 128], [200, 40, 30], [20, 180, 60], [30, 60, 220]):
            window = np.broadcast_to(np.array(colour, np.uint8), (*fe.ROI[3:1:-1], 3)).copy()
            out = fe.expose(window, 2., np.random.default_rng(3))
            self.assertEqual(out.shape, (*fe.SHAPE, 3))
            # Demosaic edges aside, interior colour is preserved within ~2 DN.
            np.testing.assert_allclose(out[2:-2, 2:-2].reshape(-1, 3).mean(0), colour, atol=2.)

    def test_noise_grows_with_gain(self) -> None:
        window = np.full((*fe.ROI[3:1:-1], 3), 90, np.uint8)
        stds = [fe.expose(window, g, np.random.default_rng(4))[2:-2, 2:-2].std() for g in fe.GAIN]
        self.assertLess(stds[0], stds[1])
        self.assertLess(stds[1], 3.)
        self.assertEqual(fe.gain(.6), fe.GAIN[0])
        self.assertEqual(fe.gain(1.4), fe.GAIN[1])

    def test_rejects(self) -> None:
        with self.assertRaises(ValueError):
            fe.expose(np.zeros((448, 544, 3), np.uint8), 2., np.random.default_rng())
        with self.assertRaises(ValueError):
            fe.expose(np.zeros((*fe.ROI[3:1:-1], 3), np.uint8), 5., np.random.default_rng())
        with self.assertRaises(ValueError):
            fe.expose(np.zeros((448, 544, 3), np.uint8), 2., np.random.default_rng())


