"""Recovery tests on the real bare cell, without a model provider or training."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import mcp
except ImportError:
    raise unittest.SkipTest('Needs uv sync --extra teacher')

from .bare import RECOVERIES, TASK, BareLab


class BareRecovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lab = BareLab(self.root, 17876020)
        self.addCleanup(self.lab.close)
        self.first = self.call('reset')
        self.run = self.lab.run

    def call(self, tool, *, error=False, **args):
        args.setdefault('state', self.lab.state)
        reply = self.lab.call(tool, args)
        self.assertEqual(reply.isError, error, reply.content[0].text)
        if not error and tool in ('reset', 'undo', 'restart'):
            self.assertIsInstance(reply.content[1], mcp.types.ImageContent)
        return reply.structuredContent

    def test_oracle(self):
        scene = self.call('scene')
        gt = scene['oracle']
        self.assertAlmostEqual(gt['mat']['top_z_mm'], 1039., places=3)
        self.assertEqual(gt['mat']['origin_mm'][:2], [390., 0.])
        self.assertEqual(len(gt['robot']['joints_rad']), 45)
        self.assertEqual(gt['portafilter']['basket_axis_station'][2] > 0, True)
        self.assertGreater(gt['tamper']['base_center_mm'][2], gt['mat']['top_z_mm'] - .1)
        self.assertGreater(gt['grinder']['button']['face_mm'][0], 350.)
        self.call('scene', state=self.first['state'] + 'x', error=True)
        self.call('act', kind='hold', values=[], duration_ms=10)
        after = self.call('scene')
        self.assertEqual(after['oracle']['tick'], 10)
        self.assertEqual(len(after['oracle']['robot']['joints_rad']), 45)
        self.assertNotEqual(after['state'], scene['state'])
        self.assertEqual(self.call('undo')['tick'], 0)
        self.assertEqual(self.call('scene')['oracle']['tick'], 0)

    def test_twist_and_feedback(self):
        self.call('act', kind='move_left', values=[300., -15., 1200., 40.], duration_ms=2200)
        xyz, rot = self.run._fk('left')
        reply = self.call('act', kind='twist_left', values=[2., 0., 0., 0., 0., 3.], duration_ms=300)
        end, orientation = self.run._fk('left')
        np.testing.assert_allclose(end - xyz, [.002, 0., 0.], atol=.0005)
        from scipy.spatial.transform import Rotation
        delta = Rotation.from_matrix(orientation @ rot.T).as_rotvec(degrees=True)
        np.testing.assert_allclose(delta, [0., 0., 3.], atol=.2)
        self.assertEqual(reply['feedback']['press_ms'], 0)
        self.assertAlmostEqual(reply['feedback']['tamper_lift_mm'],
                               1000*(self.run.cell.trace['qpos'][-1][-5] - self.run.cell.trace['qpos'][0][-5]))
        self.assertEqual(self.call('scene')['feedback'], reply['feedback'])
        with patch.dict('os.environ', COFOROBO_COMPACT_UNDO='1'):
            self.call('undo')
        np.testing.assert_array_equal(self.run._fk('left')[0], xyz)
        self.assertTrue((self.root / 'branches/b000/discarded.json').is_file())

    def test_contact_and_branch_isolation(self):
        self.call('undo', error=True)
        before = self.call('act', kind='hold', values=[], duration_ms=10)
        q = self.run.cell.data.qpos.copy()
        # A direct descent intersects the rim on this development seed.
        collision = dict(kind='move_left', values=[303., -15., 1070., 40.], duration_ms=1200)
        for branch in range(2):
            failed = self.call('act', error=True, **collision)
            self.assertIn('Unexpected contact', failed['failure'])
            self.assertEqual(failed['undo_available'], 2)
            self.call('act', error=True, kind='hold', values=[], duration_ms=1)
            self.call('undo', state=before['state'], error=True)
            restored = self.call('undo')
            self.assertEqual(restored['tick'], 10)
            self.assertIsNone(restored['failure'])
            self.assertEqual(restored['recoveries_left'], RECOVERIES-branch-1)
            np.testing.assert_array_equal(q, self.run.cell.data.qpos)
            self.assertEqual(len(self.run.cell.controller.history), 10)
            self.assertEqual(len(self.run.actions), 1)
            self.assertEqual(len(self.run.nominal), 10)
            self.assertNotEqual(before['state'], restored['state'])
            self.call('act', state=before['state'], error=True, **collision)
        branches = self.root/'branches'
        for file in ('world.npz', 'packets.npz'):
            with np.load(branches/'b000'/file) as original, np.load(branches/'b001'/file) as replay:
                for key in original.files:
                    np.testing.assert_array_equal(original[key], replay[key], err_msg=key)
        discarded = json.loads((branches/'b000'/'initial.json').read_text())
        self.assertTrue(discarded['discarded'])
        self.assertEqual(discarded['rewind_to_ms'], 10)
        self.assertIn('Unexpected contact', discarded['failure'])
        self.call('act', kind='hold', values=[], duration_ms=12)
        self.call('finish')
        self.call('restart', error=True)
        self.call('undo', error=True)
        info = json.loads((self.root/'episode'/'initial.json').read_text())
        self.assertFalse(info['discarded'])
        self.assertEqual([a['kind'] for a in info['actions']], ['hold', 'hold'])
        with np.load(self.root/'episode'/'world.npz') as world, np.load(self.root/'episode'/'packets.npz') as packets:
            self.assertEqual(world['nominal'].shape, (22, 45))
            np.testing.assert_array_equal(world['nominal'], packets['desired'])

    @unittest.skipUnless(shutil.which('bwrap') and shutil.which('prlimit'), 'Linux bubblewrap required')
    def test_notebook(self):
        def cell(code, **args):
            return self.call('compute', code=code, **args)

        code = TASK.split('```python')[1].split('```')[0]
        with patch.object(self.run.eyes, 'frame', side_effect=AssertionError('unexpected render')):
            reply = cell(code + 'measure((80,200), (150,135))')
            self.assertEqual(reply['images_returned'], 1)
            self.assertIn('XY мм', reply['stdout'])
            cell('''import os
from scipy.spatial.transform import Rotation
assert not os.path.exists('/home') and not os.path.exists('/proc')
assert 'HOME' not in os.environ
assert gt is obs['oracle'] and len(gt['robot']['joint_order']) == len(gt['robot']['joints_rad']) == 45
assert abs(gt['mat']['top_z_mm'] - 1039.) < 1e-6
assert len(gt['robot']['links_mm']) >= 40
for key in ('portafilter', 'tamper', 'grinder'):
    assert 'position_mm' in gt[key]
assert len(gt['grinder']['button']['face_mm']) == 3
assert left.shape == right.shape == (*valid.shape, 3) and depth.shape == valid.shape
assert np.array_equal(Ps[0], P)
pt = [305., 15., 1100.]
for small in [True, False]:
    np.testing.assert_allclose(top_xy(project('top', pt, shown=small), shown=small), pt[:2])
    np.testing.assert_allclose(side_z(project('side', pt, shown=small)[1], shown=small), pt[2])
before = obs['state'], left.copy()
left[:] = 0
obs['tick'] = -1''')
            self.assertIn('ZeroDivisionError', cell('k = 3; 1/0', error=True)['error'])
            self.assertEqual(cell('k * 2')['stdout'], '6\n')
            cell('assert np.array_equal(left, before[1]) and obs["tick"] == 0')
            for i in range(3):
                self.assertEqual(cell('k += 1; k')['stdout'], str(4+i)+'\n')
        self.assertEqual(self.lab.state, self.first['state'])
        self.call('camera', view='depth')
        result = cell('assert not tiles and P is None; show(valid); Image.fromarray(left)')
        self.assertEqual(result['images_returned'], 2)
        self.call('act', kind='hold', values=[], duration_ms=10)
        cell('assert obs["tick"] == 10 and obs["state"] != before[0]')
        self.call('undo')
        cell('assert k == 6 and obs["branch"] == 1 and obs["tick"] == 0')
        self.call('act', kind='hold', values=[], duration_ms=5)
        self.call('restart')
        cell('assert k == 6 and obs["branch"] == 2; measure((80,200), (150,135))')
        self.assertEqual(cell('"k" in globals()', reset=True)['stdout'], 'False\n')
        with patch('mcp_flow.notebook.TIMEOUT', .1):
            self.assertIn('session reset', cell('while True: pass', error=True)['error'])
        self.assertEqual(cell('obs["tick"]')['cell'], 1)
        self.call('finish')
        self.assertIsNone(self.run.notebook.worker)

    def test_restart_and_repeated_undo(self):
        initial = self.run.cell.data.qpos.copy()
        self.call('act', kind='hold', values=[], duration_ms=15)
        self.call('act', kind='look', values=[46.], duration_ms=25)
        rejected = self.call('act', kind='look', values=[90.], duration_ms=100, error=True)
        self.assertEqual(rejected['undo_available'], 2)
        self.assertEqual(self.call('undo')['tick'], 15)
        self.assertEqual(self.call('undo')['tick'], 0)
        for i in range(2, RECOVERIES):
            self.run.act('hold', [], 5, 'test')
            state = self.call('restart')
            self.assertNotEqual(self.first['state'], state['state'])
            self.assertEqual(state['recoveries_left'], RECOVERIES-i-1)
            self.assertEqual(state['undo_available'], 0)
            self.assertEqual(state['tick'], 0)
            self.assertEqual(state['seed'], self.first['seed'])
            np.testing.assert_array_equal(initial, self.run.cell.data.qpos)
            self.assertFalse(self.run.actions)
            self.assertFalse(self.run.cell.controller.history)
        self.run.act('hold', [], 5, 'test')
        for tool in ('undo', 'restart'):
            self.assertIn('budget', self.call(tool, error=True)['error'])
        self.assertEqual(self.call('finish')['samples'], 5)
