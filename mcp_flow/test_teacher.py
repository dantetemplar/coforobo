"""Run from the root with the teacher extra and prepared H2 assets."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

try:
    import mcp
except ImportError:
    raise unittest.SkipTest('Needs uv sync --extra teacher')

from .replay import audit
from .server import Lab, make_server


class Teacher(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.lab = Lab(self.path, budget=2)
        self.addCleanup(self.lab.close)
        with patch('mcp_flow.server.secrets.randbits', return_value=83):
            self.initial = self.call('reset', mode='new')
        self.episode = self.lab.episode

    def call(self, tool, **args):
        if tool in ('reset', 'preview', 'act', 'finish'):
            args['state'] = self.lab.state
        reply = self.lab.call(tool, args)
        self.assertFalse(reply.isError, reply.content[0].text)
        if 'camera' in reply.structuredContent:
            self.assertEqual([part.type for part in reply.content], ['text', 'image'])
        if tool in ('act', 'reset', 'observe', 'preview', 'review', 'camera'):
            self.assertIsInstance(reply.content[1], mcp.types.ImageContent)
        return reply.structuredContent

    def test_paused_stale_retry_and_abort(self):
        first = self.initial['state']
        before = self.episode.cycle.data.qpos.copy()
        self.call('observe')
        self.call('preview', kind='move', values=[300, -20, 1190, 45], duration_ms=1800)
        np.testing.assert_array_equal(before, self.episode.cycle.data.qpos)
        self.assertEqual(self.episode.cycle.data.time, 0.)
        self.assertNotIn('scene', self.initial)
        self.assertNotIn('seed', self.initial)
        args = dict(state=first, kind='hold', duration_ms=105, values=[], stop_n=None)
        for change in (dict(duration_ms=-1), dict(kind='fingers', values=[2]), dict(stop_n=-1)):
            self.assertTrue(self.lab.call('act', {**args, **change}).isError)
        self.assertEqual(self.lab.state, first)
        self.assertFalse(self.lab.call('act', args).isError)
        self.assertTrue(self.lab.call('act', args).isError)
        self.call('review', tick=100)
        self.assertEqual(self.episode.tick, 105)
        self.call('reset', mode='retry')
        self.assertEqual(self.lab.episode.seed, self.episode.seed)
        self.assertNotEqual(first, self.lab.state)
        self.assertTrue(self.lab.call('act', args).isError)
        self.assertEqual(self.episode.result['status'], 'aborted')
        self.assertEqual(audit(self.episode.folder)['steps'], 105)
        self.assertFalse(self.call('finish', note='no motion')['success'])
        self.assertTrue(self.lab.call('reset', dict(mode='new', state=self.lab.state)).isError)
        self.call('report', markdown='done')
        self.assertEqual((self.path/'report.md').read_text(), 'done')
        events = [json.loads(row) for row in (self.path/'events.jsonl').read_text().splitlines()]
        self.assertEqual([e['call_id'] for e in events[::2]], [e['call_id'] for e in events[1::2]])

    def test_teacher_views_pose_and_raw_frames(self):
        e = self.episode
        before = e.cycle.data.qpos.copy()
        original = e.frame().rgb.copy()
        pose = self.initial['object_pose']
        self.assertEqual(set(pose), {'position_mm', 'yaw_pitch_roll_deg', 'R_station_from_object'})
        np.testing.assert_allclose(pose['position_mm'], before[53:56]*1000, atol=.001)
        axis = np.array(pose['R_station_from_object'])[:, 0]
        yaw = np.deg2rad(pose['yaw_pitch_roll_deg'][0])
        np.testing.assert_allclose(axis, [np.cos(yaw), np.sin(yaw), 0], atol=1e-5)
        self.assertEqual(self.initial['camera']['view'], 'collage')
        self.assertEqual(self.initial['camera']['panels'], ['top', 'overview', 'side', 'end'])
        self.assertEqual(self.initial['camera']['tile_wh'], [560, 400])
        _, visible, raw = e.observation()
        self.assertFalse(np.array_equal(visible, raw))
        self.assertEqual(raw.shape, (800, 1120, 3))
        # Project the rolled lip, not the now hollow centre. P uses tile-local pixels.
        matrices = np.array(self.initial['camera']['P_mm'])
        self.assertEqual(matrices.shape, (4, 3, 4))
        # Sample all three rulers well away from their shared mat corner in B and D.
        for i in (1, 3):
            for axis, point in enumerate(([300, 127, 1039], [560, -50, 1039], [560, 127, 1150])):
                u, v, w = matrices[i] @ np.r_[point, 1]
                x, y = 560+round(u/w), 400*(i//2)+round(v/w)
                color = visible[y, x]
                self.assertEqual(color.argmax(), axis)
                self.assertFalse(np.array_equal(color, raw[y, x]))
        for i, P in enumerate(matrices[:2]):
            u, v, w = P @ np.r_[np.array(pose['position_mm']) + [32, 0, 12], 1]
            x, y = 560*i+round(u/w), round(v/w)
            self.assertTrue(np.any(np.all(raw[y-2:y+3, x-2:x+3] > 200, axis=-1)))
        self.assertAlmostEqual(matrices[0, 0, 0], 400/350, places=5)
        self.assertAlmostEqual(matrices[2, 1, 2], -400/275, places=5)
        clean = raw.copy()
        _, preview, _ = e.observation(np.array(pose['position_mm']))
        for i, P in enumerate(matrices):
            u, v, w = P @ np.r_[pose['position_mm'], 1]
            at = round(v/w)+400*(i//2), round(u/w)+560*(i%2)
            np.testing.assert_array_equal(preview[at], [255, 196, 33])
        for view in ('side', 'oblique', 'top', 'stereo'):
            info = self.call('camera', view=view, axes=False)
            self.assertEqual(info['object_pose'], pose)
            _, visible, raw = e.observation()
            np.testing.assert_array_equal(visible, raw)
        np.testing.assert_array_equal(raw, np.hstack(original))
        self.call('camera', view='collage', axes=False)
        _, visible, raw = e.observation()
        np.testing.assert_array_equal(visible, clean)
        np.testing.assert_array_equal(raw, clean)
        self.call('camera', view='oblique', distance_mm=450, lookat_mm=[350, 0, 1100],
                  azimuth_deg=130, elevation_deg=-60)
        self.assertTrue(self.lab.call('camera', dict(view='side', distance_mm=0)).isError)
        self.assertTrue(self.lab.call('camera', dict(view='collage', distance_mm=350)).isError)
        self.assertEqual(self.call('observe')['camera']['azimuth_deg'], 130)
        np.testing.assert_array_equal(before, e.cycle.data.qpos)
        self.assertEqual(e.tick, 0)
        self.call('act', kind='hold', duration_ms=110, values=[], stop_n=None)
        with np.load(e.folder/'frames/000000.npz') as frame:
            np.testing.assert_array_equal(frame['rgb'], original)
        with np.load(e.folder/'frames/000100.npz') as frame:
            self.assertEqual(frame['rgb'].shape, (2, 448, 544, 3))
        self.assertEqual(self.call('observe')['camera']['azimuth_deg'], 130)

    def test_depth_map_access(self):
        e = self.episode
        self.assertIn('depth', self.initial)
        self.assertGreater(self.initial['depth']['valid_fraction'], .2)
        self.assertEqual(self.initial['depth_units'], 'm')
        info = self.call('camera', view='depth')
        self.assertEqual(info['camera']['view'], 'depth')
        self.assertEqual(info['camera']['P_mm'], [])
        _, visible, raw = e.observation()
        self.assertEqual(raw.shape, (448, 544, 3))
        np.testing.assert_array_equal(visible, raw)
        with np.load(e.folder/'frames/000000.npz') as frame:
            self.assertEqual(frame['depth_m'].shape, (448, 544))
            self.assertEqual(frame['depth_valid'].dtype, bool)
            self.assertGreater(frame['depth_valid'].mean(), .2)
        self.call('camera', view='collage')
        self.call('act', kind='hold', duration_ms=100, values=[], stop_n=None)
        reply = self.lab.call('review', dict(tick=0))
        self.assertFalse(reply.isError)
        self.assertEqual([part.type for part in reply.content], ['text', 'image', 'image'])

    @unittest.skipUnless(shutil.which('bwrap') and shutil.which('prlimit'), 'Linux bubblewrap required')
    def test_isolated_compute(self):
        code = '''import os
from scipy.spatial.transform import Rotation
assert not os.path.exists('/home') and not os.path.exists('/proc')
assert 'HOME' not in os.environ
assert np.array_equal(tiles['end'], rgb[400:, 560:]) and np.array_equal(Ps[0], P)
assert depth.shape == (448, 544) and depth.dtype == np.float32
assert valid.shape == (448, 544) and valid.dtype == bool and 0 < valid.mean() < 1
print(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).shape, Ps.shape, obs['object_pose']['position_mm'])'''
        self.episode.computations_left = 2
        response = self.call('compute', code=code)
        self.assertIn('(800, 1120) (4, 3, 4)', response['stdout'])
        self.assertEqual(response['calculations_left'], 1)
        args = dict(state=self.lab.state, code='raise ValueError("bad input")')
        self.assertTrue(self.lab.call('compute', args).isError)
        self.assertIn('exhausted', self.lab.call('compute', args).structuredContent['error'])
        self.assertEqual(self.episode.tick, 0)

    def test_bottomless_balances_on_basket_and_foot(self):
        e = self.episode
        model, data = e.model, e.cycle.data
        start = data.qpos[53:56].copy()
        self.call('act', kind='hold', duration_ms=500, values=[], stop_n=None)
        forces = {}
        for i, contact in enumerate(data.contact):
            if model.geom('mat').id in contact.geom:
                wrench = np.empty(6)
                mj.mj_contactForce(model, data, i, wrench)
                other, = set(contact.geom) - {model.geom('mat').id}
                name = model.geom(other).name
                forces[name] = forces.get(name, 0.) + wrench[0]
        self.assertEqual(set(forces), {'basket_base', 'heel', 'tamper_base'})
        self.assertAlmostEqual(forces.pop('tamper_base'), .294*9.81, delta=.05)
        self.assertEqual(model.joint('tamper_free').type.item(), mj.mjtJoint.mjJNT_FREE)
        self.assertAlmostEqual(model.body('tamper').mass.item(), .294)
        tamper = data.body('tamper')
        edge_margin = model.geom('mat').size[:2] - abs(tamper.xpos[:2]-data.geom('mat').xpos[:2])
        self.assertTrue(np.all(edge_margin > model.geom('tamper_base').size[0]))
        self.assertLess(np.linalg.norm(tamper.xpos-model.body('tamper').pos), .0005)
        self.assertGreater(tamper.xmat[8], np.cos(np.deg2rad(.2)))
        with np.load(e.folder/'step_000000/world.npz') as world:
            self.assertAlmostEqual(world['mat_n'][-1], .38*9.81, delta=.05)
        self.assertGreater(min(forces.values()), .05)
        self.assertAlmostEqual(sum(forces.values()), .38*9.81, delta=.05)
        self.assertLess(np.linalg.norm(data.qpos[53:56]-start), .0005)
        self.assertGreater(data.body('basket').xmat[8], np.cos(np.deg2rad(.2)))

    def test_forbidden_contact_keeps_final_control(self):
        self.call('act', kind='move', duration_ms=1600, values=[300, 40, 1200, 45], stop_n=None)
        failed = self.call('act', kind='shift', duration_ms=1750, values=[0, 0, -169], stop_n=None)
        self.assertEqual(failed['stop'], 'physical_failure')
        score = self.call('finish', note='deliberate collision')
        self.assertFalse(score['success'])
        self.assertEqual(score['failure'], 'Unexpected contact')
        self.assertEqual(audit(self.episode.folder)['steps'], failed['end_tick'])

    def test_visual_commands_and_independent_replay(self):
        initial_rgb = self.episode.observation()[2].copy()
        # A scripted regression fixture only. Neither server nor Pi prompt gets the sequence.
        for kind, ms, values in [('move', 1600, [290.14, -49.82, 1198, 46.5]),
                                 ('shift', 1450, [0, 0, -125]), ('fingers', 550, [.75]),
                                 ('fingers', 400, [1]), ('hold', 80, []),
                                 ('shift', 1450, [0, 0, 125]), ('hold', 1200, [])]:
            result = self.call('act', kind=kind, duration_ms=ms, values=values, stop_n=None)
            self.assertEqual(result['stop'], 'completed')
        lifted_rgb = self.episode.observation()[2]
        for row in np.vsplit(initial_rgb != lifted_rgb, 2):
            for panel in np.hsplit(row, 2):
                self.assertGreater(panel.mean(), .01)
        stopped = self.call('act', kind='hold', duration_ms=100, values=[], stop_n=.5)
        self.assertEqual(stopped['stop'], 'contact')
        self.assertEqual(stopped['end_tick']-stopped['start_tick'], 1)
        score = self.call('finish', note='test')
        self.assertTrue(score['success'], score)
        self.assertGreaterEqual(score['final_hold_ms'], 1000)
        self.assertEqual(audit(self.episode.folder)['steps'], 6731)


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            lab = Lab(Path(temp))
            server = make_server(lab)
            tools = {t.name for t in await server.list_tools()}
            self.assertEqual(tools, {'reset', 'observe', 'camera', 'compute', 'preview', 'review', 'act', 'finish', 'report'})
            reply = await server.call_tool('observe', {})
            self.assertTrue(reply.isError)
            self.assertEqual(reply.structuredContent['state'], 'start')
