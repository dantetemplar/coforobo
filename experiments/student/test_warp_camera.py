"""Ray calibration tests: no CUDA, Warp or active GL context required."""
import unittest
from types import SimpleNamespace

import numpy as np

from coforobo.perception.stereo_rgbd import FOCAL
from experiments.student.warp_camera import intrinsics


class RectificationTest(unittest.TestCase):
    def test_pixel_centers_and_signed_principal_offset(self):
        g = SimpleNamespace(width=608, height=448, cx=387.3888473175917, cy=223.5)
        for w,h in ((256,192),(512,384),(608,448)):
            fx,fy,cx,cy = intrinsics(g,w,h)
            u,v = np.array([0, w//2, w-1]), np.array([0,h//2,h-1])
            # Perspective projection convention in mujoco-warp 4.1 compute_ray.
            np.testing.assert_allclose((u+.5-w/2+cx)/fx, ((u+.5)*g.width/w-.5-g.cx)/FOCAL)
            np.testing.assert_allclose((h/2-cy-v-.5)/fy, (g.cy+.5-(v+.5)*g.height/h)/FOCAL)

    def test_optical_axis_at_half_pixel(self):
        g = SimpleNamespace(width=608, height=448, cx=303.5, cy=223.5)
        np.testing.assert_allclose(intrinsics(g,608,448),(FOCAL,FOCAL,0.,0.), rtol=1e-12)
