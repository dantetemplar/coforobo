"""Timing, direction, integrity and isolation of external force graphics."""
import unittest

import mujoco as mj
import numpy as np

from experiments.common.push_video import Marker, Overview, TRACE_MS, add_arrows, markers


class ReplayMarkers(unittest.TestCase):
    def test_from_record_not_an_inferred_event(self):
        log = dict(dose=np.zeros(200), dt=.001)
        self.assertEqual(markers(log), [])
        trace = np.zeros((200, 6))
        trace[60:160, 1] = 42.
        log.update(torso_push=[60, 100, 0., 42.], torso_force=trace, air_impulse=[60, 50, 3.8, -5.3])
        robot, tool = markers(log)
        self.assertNotEqual(robot.color, tool.color)
        self.assertIsNone(robot.age(59))
        self.assertLess(robot.age(60), 0)
        self.assertLess(robot.age(159), 0)
        self.assertEqual(tool.age(110), 0)
        self.assertEqual(robot.age(160), 0)
        self.assertIsNone(robot.age(160+TRACE_MS))
        trace[160, 1] = 42.
        with self.assertRaises(AssertionError):
            markers(log)

    def test_truncation_and_tool_timings(self):
        log = dict(dt=.001, dose=np.zeros(109), robot_target='head', robot_push=[100, 100, -12., 0.],
                   robot_force=np.zeros((109, 6)))
        log['robot_force'][100:, 0] = -12.
        self.assertEqual(markers(log), [Marker('head', 100, 9, -12., 0.)])
        for dt, duration in ((.001, 25), (.020, 20)):
            record = dict(dt=dt, dose=np.zeros(200), disturbance=[40, 4., 1.])
            if dt == .02:
                record['qpos_before'] = np.zeros(200)
            self.assertEqual(markers(record)[0].duration, duration)

    def test_3d_arrow_geometry_and_fade(self):
        model = mj.MjModel.from_xml_string('<mujoco><worldbody><body name="head_yaw_link">'
                                           '<geom type="sphere" size=".08"/></body></worldbody></mujoco>')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        scene = mj.MjvScene(model, maxgeom=8)
        pulse = Marker('head', 200, 100, -12., 0.)
        for ms in (199, 300+TRACE_MS):
            add_arrows(scene, data, [pulse], ms)
            self.assertEqual(scene.ngeom, 0)
        levels = []
        for elapsed in (-1, 0, TRACE_MS//4, TRACE_MS//2, 3*TRACE_MS//4):
            scene.ngeom = 0
            add_arrows(scene, data, [pulse], 300+elapsed)
            self.assertEqual(scene.ngeom, 1)
            arrow = scene.geoms[0]
            self.assertEqual(arrow.type, mj.mjtGeom.mjGEOM_ARROW)
            self.assertEqual(arrow.category, mj.mjtCatBit.mjCAT_DECOR)
            np.testing.assert_allclose(arrow.mat[:, 2], [-1., 0., 0.], atol=1e-6)
            tip = arrow.pos + .5*arrow.size[2]*arrow.mat[:, 2]
            np.testing.assert_allclose(tip, [.083, 0., 0.], atol=1e-6)
            levels.append(arrow.rgba[3])
        np.testing.assert_allclose(levels, [1., 1., .84375, .5, .15625])
        self.assertEqual(model.ngeom, 1)
        self.assertFalse(data.xfrc_applied.any())

    def test_only_first_camera_gets_arrows(self):
        model = mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="eye" pos="0 0 1"/>'
                                           '<body name="head_yaw_link"><geom type="sphere" size=".08"/>'
                                           '</body></worldbody></mujoco>')
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        with mj.Renderer(model, height=180, width=320) as renderer:
            camera = mj.MjvCamera()
            camera.azimuth, camera.elevation, camera.distance = 270, -15, 1.
            renderer.update_scene(data, camera='eye')
            clean = renderer.render()
            overview = Overview(renderer, [Marker('head', 200, 100, -12., 0.)], 200)
            overview.update_scene(data, camera=camera)
            self.assertEqual(renderer.scene.ngeom, 2)
            overview.render()
            overview.update_scene(data, camera='eye')
            self.assertEqual(renderer.scene.ngeom, 1)
            np.testing.assert_array_equal(overview.render(), clean)
