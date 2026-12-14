"""Replay composition and timing, without a GPU or a full episode."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageColor

import coforobo.render.video_layout as layout
from coforobo.render.stream_video import correction_chart


class Renderer:
    def __init__(self, height):
        self.height = height

    def update_scene(self, data, camera):
        self.camera = camera

    def render(self):
        if self.camera == 'head_left':
            value = 130
        else:
            value = 200 if self.camera.distance < .6 else 60
        return np.full((self.height, layout.MAIN, 3), value, dtype=np.uint8)


class ReplayTest(unittest.TestCase):
    @patch.object(layout, 'ROBOT', 'h2')
    def test_inset_stays_on_main_view_during_events(self):
        log = dict(basket_xyz=np.array([[.3, .05, 1.1]]), grip_n=[[14., 7., 8.]], pad_n=[1.], dt=.02)
        for height in (900, 960):
            with self.subTest(height=height):
                renderer = Renderer(height)
                base = np.asarray(layout.compose(renderer, None, log, 0, 1000))
                event = np.asarray(layout.compose(renderer, None, log, 0, 1000,
                                   event=lambda ms, h: Image.new('RGB', (layout.SIDE, h), 'red')))
                self.assertEqual(base.shape, (height, layout.WIDTH, 3))
                left, top, right, bottom = layout.inset_box(height)
                self.assertEqual((right-left, bottom-top), (380, 304))
                self.assertGreater(left, layout.MAIN//2)
                self.assertEqual(layout.MAIN-right, height-bottom)
                self.assertLess(right, layout.MAIN)
                self.assertGreater(top, height//2)
                self.assertTrue(np.all(base[top+10:bottom-10, left+10:right-10] == 200))
                np.testing.assert_array_equal(base[:, :layout.MAIN], event[:, :layout.MAIN])
                mid = height//2
                side = layout.MAIN+layout.GAP
                np.testing.assert_array_equal(base[:mid, side:], event[:mid, side:])
                self.assertTrue(np.all(base[150:mid, side:] == 130))
                self.assertTrue(np.all(base[mid:, side:] == ImageColor.getrgb(layout.INK)))
                self.assertTrue(np.all(event[mid+layout.GAP:, side:] == [255, 0, 0]))

    def test_time_and_speed_are_on_the_main_view(self):
        log = dict(basket_xyz=np.array([[.3, .05, 1.1]]), pad_n=[0.], dt=.001)
        for slow, speed in [(False, 'x1'), (True, 'x0.25')]:
            with patch.object(layout, 'label', wraps=layout.label) as draw:
                layout.compose(Renderer(900), None, log, 0, 2310, slow=slow)
            captions = [call.args[3] for call in draw.call_args_list]
            self.assertEqual(captions[:2], ['02.31 s', speed])
            self.assertTrue(all(caption.isascii() for caption in captions))
            self.assertNotIn('Robot view', captions)

    def test_touch_scale_interpolates_and_clamps(self):
        for force, color in layout.TOUCH_SCALE:
            self.assertEqual(layout.touch_color(force), color)
        self.assertEqual(layout.touch_color(-1), layout.touch_color(0))
        self.assertEqual(layout.touch_color(24), layout.touch_color(11))
        midpoint = np.mean([layout.touch_color(1), layout.touch_color(4)], axis=0)
        np.testing.assert_allclose(layout.touch_color(2.5), midpoint, atol=.5)

    def test_equal_forces_match_across_hands_and_displays(self):
        force = 4.
        cells = np.zeros((1, 2, 33))
        cells[0, :, 0] = force
        log = dict(grip_n=[[force]*3], pad_n=[force])
        for samples in (cells, None):
            view = Image.new('RGB', (layout.SIDE, 450))
            with patch.object(layout, 'label', wraps=layout.label) as draw:
                layout.touch_overlay(view, log, 0, 0, samples)
            colors = {call.args[3]: call.args[5] for call in draw.call_args_list}
            self.assertEqual(colors['4.0'], layout.touch_color(4))
            self.assertEqual(colors['4.0 N'], layout.touch_color(1))
            self.assertEqual(colors['Index'], layout.TOUCH_LABEL)
            if samples is not None:
                self.assertEqual(colors['0.0'], layout.TOUCH_ZERO)
            for left in (12, view.width-layout.HAND_WIDTH-12):
                point = (left+24, 105) if samples is not None else (left+80, 55)
                self.assertEqual(view.getpixel(point), layout.touch_color(force))

    def test_hand_total_and_rounded_zero_colors(self):
        for force, display, color in [(0.04, '0.0 N', layout.TOUCH_ZERO),
                                      (0.1, '0.1 N', layout.touch_color(1)),
                                      (16., '16.0 N', layout.touch_color(4)),
                                      (44., '44.0 N', layout.touch_color(11))]:
            with self.subTest(force=force), patch.object(layout, 'label') as draw:
                layout.force_label(None, 0, 0, force, total=True)
                self.assertEqual(draw.call_args.args[3], display)
                self.assertEqual(draw.call_args.args[5], color)

    def test_maps_use_trailing_samples_and_stay_in_their_corners(self):
        cells = np.zeros((42, 2, 33))

        def overlay():
            view = Image.new('RGB', (layout.SIDE, 450))
            layout.touch_overlay(view, {}, 0, 40, cells)
            return np.asarray(view)

        baseline = overlay()
        cells[[20, 41]] = 10.
        np.testing.assert_array_equal(overlay(), baseline)
        mid = layout.SIDE//2
        for hand, channel, region in [(0, 0, slice(0, mid)), (1, 32, slice(mid, None))]:
            cells[21, hand, channel] = 10.
            changed = np.any(overlay() != baseline, axis=-1)
            self.assertTrue(changed[:150, region].any())
            changed[:150, region] = False
            self.assertFalse(changed.any())
            cells[21, hand, channel] = 0.

    def test_contact_history_uses_only_completed_intervals(self):
        for dt in (.001, .02):
            with self.subTest(dt=dt):
                log = dict(dt=dt, grip_n=np.zeros((100, 3)), pad_n=np.zeros(100))
                initial = np.asarray(layout.contact_chart(log, 40, 444))
                log['grip_n'][round(.04/dt):, 0] = 10.
                np.testing.assert_array_equal(layout.contact_chart(log, 59, 444), initial)
                self.assertTrue(np.any(layout.contact_chart(log, 60, 444) != initial))

    def test_load_graph_never_previews_an_unfinished_window(self):
        forces = np.zeros(1100)
        series = [('Measured', forces, layout.TEAL)]
        self.assertIsNone(layout.load_chart(10999, 330, series))
        self.assertIsNone(layout.load_chart(21400, 330, series))
        initial = np.asarray(layout.load_chart(12000, 330, series))
        forces[600] = 20.
        np.testing.assert_array_equal(layout.load_chart(12019, 330, series), initial)
        self.assertTrue(np.any(layout.load_chart(12020, 330, series) != initial))

    def test_no_confidence_plot_with_or_without_stereo(self):
        log = dict(stream_active=np.zeros(14, bool), stream_locked=np.zeros(14, bool),
                   stream_confidence=np.zeros(14), image_ms=np.array([1200]))
        self.assertIsNone(correction_chart(log, 1300, 444))
        log['rgb'] = np.zeros((1, 2, 448, 544, 3), dtype=np.uint8)
        panel = np.asarray(correction_chart(log, 1300, 444))
        log['stream_confidence'][:] = 1.
        np.testing.assert_array_equal(correction_chart(log, 1300, 444), panel)
        self.assertTrue(np.all(panel[-70:] == ImageColor.getrgb(layout.PANEL)))

    def test_full_color_stereo_preserves_both_cameras_and_edges(self):
        rgb = np.zeros((1, 2, 448, 544, 3), dtype=np.uint8)
        rgb[0, 0] = [210, 80, 10]
        rgb[0, 1] = [10, 80, 210]
        rgb[:, :, :24] = [0, 255, 0]
        rgb[:, :, -24:] = [255, 0, 255]
        rgb[:, :, :, :24] = [255, 0, 0]
        rgb[:, :, :, -24:] = [0, 0, 255]
        log = dict(image_ms=np.array([1200]), rgb=rgb, stream_active=np.zeros(14, bool))
        panel = np.asarray(correction_chart(log, 1299, 444))
        for left, color in [(22, [210, 80, 10]), (323, [10, 80, 210])]:
            # Native 544:448 aspect ratio, fitted to 289:238.
            view = panel[103:341, left:left+289]
            np.testing.assert_array_equal(view[119, 144], color)
            np.testing.assert_array_equal(view[0, 144], [0, 255, 0])
            np.testing.assert_array_equal(view[-1, 144], [255, 0, 255])
            np.testing.assert_array_equal(view[119, 0], [255, 0, 0])
            np.testing.assert_array_equal(view[119, -1], [0, 0, 255])

    def test_correction_chart_never_previews_a_stereo_sample(self):
        log = dict(image_ms=np.array([1200, 1300]), rgb=np.zeros((2, 2, 448, 544, 3), dtype=np.uint8),
                   stream_active=np.zeros(14, bool), stream_locked=np.zeros(14, bool),
                   stream_confidence=np.zeros(14))
        initial = np.asarray(correction_chart(log, 1200, 330))
        log['rgb'][1] = 255
        log['stream_confidence'][13] = 1.
        np.testing.assert_array_equal(correction_chart(log, 1299, 330), initial)
        self.assertTrue(np.any(correction_chart(log, 1300, 330) != initial))


if __name__ == '__main__':
    unittest.main()
