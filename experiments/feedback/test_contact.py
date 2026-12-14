"""Sensor and controller invariants, independent of successful task logs."""
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from coforobo.world.wrist_observer import CHECKPOINT, WristObserver
from experiments.feedback.contact import score
from experiments.common.dex3 import CHANNELS, MAX_N, SLOTS, Dex3Skin, WarpSkin, layout, sdk_raw
from experiments.common.policy import EARLY, REFERENCE, ROOT, Gains, WristPolicy
from experiments.feedback.touch import TouchPolicy


class HandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(ROOT/'out/pickup.xml'))

    def test_sdk_unused_slots_and_missing_group(self):
        groups = [SimpleNamespace(pressure=np.full(12, 30000.), lost=0) for _ in range(9)]
        for k, (group, slot) in enumerate(CHANNELS):
            groups[group].pressure[slot] = k
        state = SimpleNamespace(press_sensor_state=groups)
        np.testing.assert_array_equal(sdk_raw(state), np.arange(33))
        self.assertEqual(CHANNELS[7:11], ((2, 0), (2, 2), (2, 9), (2, 11)))
        with self.assertRaises(ValueError):
            sdk_raw(state, slots=((0, 0, 9, 11), *SLOTS[1:]))
        groups[2].lost = 1
        with self.assertRaises(ValueError):
            sdk_raw(state)
        groups.pop()
        with self.assertRaises(ValueError):
            sdk_raw(state)

    def test_all_66_centers_and_pressure_conservation(self):
        for side in range(2):
            ids = []
            for name, patch in layout(side):
                self.assertGreater(self.model.body(name).id, 0)
                for i, point in enumerate(patch.centers):
                    out = np.zeros((2, 33))
                    patch.deposit(out, point, patch.normals[i], 4.)
                    self.assertAlmostEqual(out.sum(), 4.)
                    self.assertEqual(out[1-side].sum(), 0.)
                    self.assertEqual(out[side].argmax(), patch.start+i)
                    ids.append(patch.start+i)
                    out.fill(0.)
                    patch.deposit(out, point, -patch.normals[i], 4.)
                    self.assertEqual(out.sum(), 0.)
            self.assertEqual(ids, list(range(33)))

    def test_local_contact_independent_of_partner_and_geom_order(self):
        skin = Dex3Skin(self.model)
        data = mj.MjData(self.model)
        mj.mj_forward(self.model, data)
        body = self.model.body('left_hand_middle_1_link').id
        patch = skin.patches[body]
        geom = self.model.body_geomadr[body]
        rot = data.xmat[body].reshape(3, 3)
        p = data.xpos[body] + rot @ patch.centers[1]
        normal = rot @ patch.normals[1]
        a, b = np.zeros((2, 2, 33))
        skin.project(a, [geom, self.model.geom('mat').id], p, normal, 3., data.xpos, data.xmat)
        skin.project(b, [self.model.geom('handle').id, geom], p, -normal, 3., data.xpos, data.xmat)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(a.sum(), 3.)
        self.assertEqual(a[0].argmax(), 12)
        # qpos0 has the left hand inside the station, unlike the actual reset.
        with np.load(ROOT/'out/night/warp_stream_v1.npz', allow_pickle=False) as log:
            data.qpos[:52] = log['qpos_before'][0, :52]
        mj.mj_forward(self.model, data)
        self.assertFalse(skin.sample(data).any())

    def test_warp_elliptic_reader_rejects_bad_addresses(self):
        # Fake CPU views expose only a single contact. Excluded constraints
        # must not accidentally read the last EFC entry via index -1.
        def view(values):
            return SimpleNamespace(numpy=lambda: np.asarray(values))
        skin = WarpSkin.__new__(WarpSkin)
        Dex3Skin.__init__(skin, self.model)
        d = mj.MjData(self.model)
        mj.mj_forward(self.model, d)
        body = self.model.body('right_hand_index_1_link').id
        patch = skin.patches[body]
        rot = d.xmat[body].reshape(3, 3)
        c = SimpleNamespace(geom=view([[self.model.geom('finger_pad').id, 0]]), efc_address=view([[-1]]),
                            pos=view([d.xpos[body]+rot@patch.centers[0]]), frame=view([[rot@patch.normals[0]]]))
        skin.data = SimpleNamespace(contact=c, nacon=view([1]), efc=SimpleNamespace(force=view([[3.]])),
                                    xpos=view([d.xpos]), xmat=view([d.xmat.reshape(-1, 3, 3)]))
        self.assertFalse(skin.read().any())
        c.efc_address = view([[0]])
        self.assertEqual(skin.read()[1, 18], 3.)

    def test_readout_threshold_and_saturation(self):
        np.testing.assert_array_equal(Dex3Skin.readout(np.array([.01, 1., 50.])), [0., 1., MAX_N])


class FeedbackTests(unittest.TestCase):
    def test_bounded_gains_and_reference_parity(self):
        with self.assertRaises(ValueError):
            Gains(6., 3., 1., 1.41)
        with self.assertRaises(ValueError):
            Gains(np.nan, 3., 1., 1.)
        policy = WristPolicy(REFERENCE)
        observer = WristObserver(CHECKPOINT)
        rng = np.random.default_rng(42)
        command = np.zeros(7)
        command[1] = .129
        for measured in rng.normal(command, .015, (100, 7)):
            self.assertEqual(policy.fraction(command, measured), observer.fraction(command, measured))

    def test_tactile_intervention_with_identical_encoder_history(self):
        cells = np.zeros((2, 33))
        on = TouchPolicy(lambda: cells)
        off = TouchPolicy(lambda: cells, enabled=False)
        q = np.zeros(7)
        q[1] = .129
        for _ in range(100):
            self.assertEqual(on.fraction(q, q), off.fraction(q, q))
        cells[0, [5, 12, 19]] = [18., 8., 8.]
        for _ in range(250):
            self.assertEqual(on.fraction(q, q), off.fraction(q, q))
        cells[0, [12, 19]] = [13., 5.]
        for _ in range(60):
            live, blind = on.fraction(q, q), off.fraction(q, q)
            self.assertLessEqual(live, 1.)
            self.assertLessEqual((live-blind)*EARLY.cap_mm, .35+1e-10)
        self.assertGreater(live, blind)
        q[1] = 0.
        self.assertEqual(on.fraction(q, q), 0.)

    def test_missing_frame_and_button_overload(self):
        q = np.zeros(7)
        for invalid in [np.zeros(33), np.full((2, 33), np.nan), np.full((2, 33), 30000.)]:
            with self.assertRaises(ValueError):
                TouchPolicy(lambda: invalid).fraction(q, q)
        cells = np.zeros((2, 33))
        cells[1, 18] = 10.
        on = TouchPolicy(lambda: cells)
        with self.assertRaisesRegex(RuntimeError, 'right index'):
            for _ in range(50):
                on.fraction(q, q)

    def test_no_contact_reward_hack(self):
        grip, seated = np.full(100, 5.), np.ones(100, bool)
        empty = np.zeros(100)
        held = score(grip, grip, seated, empty)
        for bad in (score(empty, grip, ~seated, empty), score(grip, empty, seated, empty),
                    score(np.full(100, 12.01), grip, seated, empty)):
            self.assertFalse(bad['valid_contact'])
            self.assertLess(bad['reward'], held['reward'])
