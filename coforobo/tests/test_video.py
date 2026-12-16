"""Display-only RGB-D scale and replay container checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import av
import mujoco as mj
import numpy as np
from PIL import Image

from coforobo.audit.video import FAR, FPS, NEAR, depth_rgb, encode
from coforobo.env.bed import FLOOR, POINTS
from coforobo.env.granules import PITCH
from coforobo.rendering import FLECKS, SurfaceView, ground_flecks, pile_boxes, split_packets
from coforobo.scene.tools.portafilter import SCREEN_EDGE, SHOULDER


class ReplayVideo(TestCase):
    def test_grounds_fit_inside_basket_during_filling(self):
        # Inspect actual MuJoCo scene boxes, without requiring an OpenGL context.
        model = mj.MjModel.from_xml_string('<mujoco><worldbody><body name="basket"/></worldbody></mujoco>')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        scene = mj.MjvScene(model, maxgeom=2*len(POINTS)+1)
        view = SurfaceView(Mock(scene=scene))
        view.shallow, view.fill = True, 1.
        for depth in (.001, .0034, .005):
            scene.ngeom = 0
            view.height = FLOOR+depth+np.linspace(0., .001, len(POINTS))
            view.update_scene(data, camera='test')
            boxes = [g for g in scene.geoms[:scene.ngeom] if g.type == mj.mjtGeom.mjGEOM_BOX]
            pos = np.array([g.pos for g in boxes])
            half = np.array([g.size for g in boxes])
            corner = np.linalg.norm(np.abs(pos[:, :2])+half[:, :2], axis=1)
            low = pos[:, 2]-half[:, 2] < SHOULDER[1]*.001-1e-7
            self.assertTrue(np.all(corner < np.where(low, SCREEN_EDGE[0], SHOULDER[0])*.001))
            self.assertAlmostEqual(float(np.max(pos[:, 2]+half[:, 2])), FLOOR+depth+.001)

    def test_ground_texture_preserves_packets(self):
        packets = np.array([[.4163, .263, 1.20, .002], [.36, .04, 1.041, .002]])
        for count in (FLECKS, 4, 1):
            xyz, half, shades = ground_flecks(packets, len(packets)*count)
            np.testing.assert_allclose(xyz.reshape(-1, count, 3).mean(1), packets[:, :3])
            volume = ((2*half)**3).reshape(-1, count).sum(1)
            np.testing.assert_allclose(volume, 4*np.pi*packets[:, 3]**3/3)
            # Adding/removing airborne packets must not reshuffle the pile.
            for values, pile in zip((xyz, half, shades), ground_flecks(packets[1:], count), strict=True):
                np.testing.assert_array_equal(values[count:], pile)
        self.assertLess(float(np.max(ground_flecks(packets, 1000)[1])), .0007)

    def test_pile_uses_cells_not_packet_count(self):
        radius = .0018
        rise = 4*np.pi*radius**3/(3*PITCH**2)
        cloud = np.array([[.415, .023, 1.15, radius]] + [
            [x*PITCH, 13*PITCH, base+radius+i*rise, radius]
            for x, base in [(97, 1.039), (142, 1.035)] for i in range(12)])
        for dtype in (np.float32, np.float64):
            air, settled = split_packets(cloud.astype(dtype))
            self.assertEqual(len(air), 1)
            self.assertEqual(len(settled), 24)
            for cap, count in [(2, 2), (10, 8), (1000, 18)]:
                pos, size, shades = pile_boxes(settled, cap)
                self.assertEqual(len(shades), count)
                base = (pos[:, 2]-size[:, 2]).reshape(2, -1)
                np.testing.assert_allclose(base.T, np.tile([1.039, 1.035], (count//2, 1)), atol=1e-6)
                volume = (2*size).prod(axis=1).reshape(2, -1).sum(axis=1)
                np.testing.assert_allclose(volume, 12*rise*PITCH**2, rtol=1e-6)
                self.assertTrue((size > 0).all())
                for a, b in zip((pos, size, shades), pile_boxes(settled[::-1], cap), strict=True):
                    np.testing.assert_allclose(a, b)
            with self.assertRaises(ValueError):
                pile_boxes(settled, 1)

    def test_depth_scale_is_absolute(self):
        rgb = depth_rgb(np.array([[0, np.nan, np.inf, .01, NEAR, .6, FAR, 10.]]))[0]
        self.assertFalse(rgb[:3].any())
        np.testing.assert_array_equal(rgb[3], rgb[4])
        np.testing.assert_array_equal(rgb[5], depth_rgb(np.array([[.6]]))[0, 0])
        np.testing.assert_array_equal(rgb[6], rgb[7])
        self.assertGreater(rgb[4, 0], rgb[4, 2])
        self.assertLess(rgb[6, 0], rgb[6, 2])

    def test_replay_formats(self):
        with TemporaryDirectory() as folder:
            for ext, codec in (('mp4', 'h264'), ('webm', 'vp9')):
                path = Path(folder) / f'demo.{ext}'
                encode(path, [Image.new('RGB', (160, 90), c) for c in ('red', 'blue')])
                with av.open(str(path)) as clip:
                    stream = clip.streams.video[0]
                    self.assertEqual(stream.codec_context.name, codec)
                    self.assertEqual(stream.average_rate, FPS)
                    self.assertEqual([frame.time for frame in clip.decode(stream)], [0., 1 / FPS])
