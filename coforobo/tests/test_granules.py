"""Hybrid dispenser, moving bed, unsupported material and mass ledger."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from io import BytesIO
from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareCell, BareStation
from coforobo.env.bed import FLOOR, POINTS
from coforobo.env.press_cell import AREA, DOSE, PATCH_AREA, Grounds
from coforobo.env.station import DOSE_MS
from coforobo.rendering import particle_frames

TARGET = np.array([.416, .265, 1.190])
DOCK = TARGET+[.001, 0., -.003]
LEVEL = np.eye(3)


class HybridCoffee(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.domain = BareStation.draw(17876001)
        cls.full = cls.domain.material()
        for ms in range(0, 4001, 10):
            cls.full.integrate(ms, min(1., ms/DOSE_MS), DOCK, LEVEL, TARGET)

    def check_mass(self, bed: Grounds):
        stream = bed.grains
        assert stream is not None
        self.assertAlmostEqual(bed.mass.sum()+DOSE*(stream.weight.sum()+bed.lost), DOSE*bed.fill, places=12)
        budget = bed.mass_budget()
        self.assertAlmostEqual(budget['dispensed'], sum(budget[k] for k in ('basket', 'airborne', 'spilled')), places=12)
        self.assertTrue((bed.h >= 0).all())

    def test_offsets_and_rim(self):
        losses = []
        for mm in (0, 10, 20, 30, 50, 250):
            bed = self.domain.material()
            position = DOCK+[0., mm*.001, 0.]
            for ms in range(0, 5001, 10):
                bed.integrate(ms, min(1., ms/DOSE_MS), position, LEVEL, TARGET)
                self.check_mass(bed)
                if ms == 10:
                    self.assertGreater(bed.fill, 0.)
                    self.assertFalse(bed.h.any())  # Still in flight
            stream = bed.grains
            assert stream is not None
            if mm == 30:
                self.assertGreater(stream.rim_hits, 0)
            if mm >= 50:
                self.assertFalse(bed.h.any())
                self.assertAlmostEqual(bed.lost, 1.)
                self.assertGreater(len(stream.settled), 0)
            losses.append(bed.lost)
        self.assertEqual(losses[0], 0.)
        self.assertLess(losses[1], losses[2])
        self.assertLess(losses[2], losses[3])
        self.assertLess(losses[3], 1.)

    def test_tilt_and_inversion(self):
        for angle in (15, 30, 45, 60, 90, 180):
            bed = deepcopy(self.full)
            for k in range(240):
                r = Rotation.from_euler('x', angle*min(1., k/120), degrees=True)
                bed.integrate(4010+k*10, 1., DOCK, r.as_matrix(), TARGET)
                self.check_mass(bed)
            if angle == 180:
                self.assertAlmostEqual(bed.lost, 1.)
                self.assertFalse(bed.h.any())
            elif angle >= 60:
                self.assertGreater(bed.lost, .02)
            else:
                self.assertGreater(bed.h.sum(), 0.)

    def test_downhill_motion_precedes_inversion(self):
        # Same continuous tilt and dose for live scenes and archived hybrid-1.
        for version in ('hybrid-1', 'hybrid-2'):
            record = dict(asdict(self.domain), coffee=version)
            bed = BareStation.from_record(record).material()
            for ms in range(0, 4001, 10):
                bed.integrate(ms, min(1., ms/DOSE_MS), DOCK, LEVEL, TARGET)
            for k in range(1, 101):
                angle = 72*(k/100)**2
                r = Rotation.from_euler('x', angle, degrees=True).as_matrix()
                bed.integrate(4000+10*k, 1., DOCK, r, TARGET)
                self.check_mass(bed)
            remain = bed.h.sum()/bed.capacity
            if version == 'hybrid-1':
                self.assertGreater(remain, .9)
            else:
                self.assertLess(remain, .7)
                self.assertGreater(remain, .05)
                self.assertLess(bed.h @ POINTS[:, 1]/bed.h.sum(), -.008)
                self.assertGreater(np.mean(bed.h < .0005), .2)

    def test_transfer_stop_and_swirl(self):
        bed = deepcopy(self.full)
        height = float(np.max(bed.h))
        for k in range(201):
            shift = .075*(1-np.cos(np.pi*k/200))
            bed.integrate(4010+k*10, 1., DOCK+[0., -shift, 0.], LEVEL, TARGET)
        self.assertAlmostEqual(float(np.max(bed.h)), height, delta=.0003)
        self.assertAlmostEqual(bed.lost, 0.)
        before = bed.h.std()
        for k in range(200):
            angle = .24*np.sin(2*np.pi*k/50)
            bed.integrate(6020+k*10, 1., DOCK+[0., -.15, 0.], Rotation.from_euler('z', angle).as_matrix(), TARGET)
        self.assertLess(bed.h.std(), .85*before)
        self.check_mass(bed)
        bed = deepcopy(self.full)
        for k in range(1, 52):
            bed.integrate(4000+k*10, 1., DOCK+[.00004*k*k, 0., 0.], LEVEL, TARGET)
        x = POINTS[:, 0]
        previous = bed.h @ x/bed.h.sum()
        bed.integrate(4520, 1., DOCK+[.00004*51**2, 0., 0.], LEVEL, TARGET)
        self.assertGreater(bed.h @ x/bed.h.sum(), previous)
        self.check_mass(bed)

    def test_pressed_layer_stays_bound(self):
        for uniform in (False, True):
            bed = deepcopy(self.full)
            if uniform:
                bed.h.fill(bed.h.mean())
                bed.update_heights()
            for _ in range(500):
                bed.advance(50.*PATCH_AREA/AREA)
            self.assertTrue(float(np.min(bed.depth)) > 0)
            puck = bed.surface()
            bed.integrate(4100, 1., DOCK, np.diag([1., -1., -1.]), TARGET)
            np.testing.assert_array_equal(puck, bed.surface())
            self.assertAlmostEqual((puck-FLOOR) @ bed.density*AREA/len(POINTS), DOSE)

    def test_dispenser_and_recording(self):
        # Exercise only switch mechanics; neither good seating nor a grasp required.
        cell = BareCell.__new__(BareCell)
        cell.powder = self.domain.material()
        self.assertTrue(cell.hybrid_coffee)
        for _ in range(79):
            self.assertIsNone(cell.dispense(.006, 1., False, False))
        self.assertEqual(cell.dose, 0.)
        cell.dispense(.006, 1., False, False)
        for _ in range(DOSE_MS-1):
            cell.dispense(0., 0., False, False)
        self.assertEqual(cell.dose, 1.)
        self.assertIsNotNone(cell.coffee_fault)
        record = asdict(self.domain)
        del record['coffee']
        self.assertIsNone(BareStation.from_record(record).material().grains)
        bed = cell.powder
        for i in range(6):
            bed.integrate(i*10, i/350, DOCK, LEVEL, TARGET)
            cloud = bed.particles()
            assert cloud is not None
            bed.particle_frames.append(cloud)
        buf = BytesIO()
        log = bed.particle_log()
        np.savez(buf, particle_offsets=log['particle_offsets'], particles=log['particles'])
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as archive:
            frames = particle_frames(archive)
            assert frames is not None
            for a, b in zip(frames, bed.particle_frames, strict=True):
                np.testing.assert_array_equal(a, b)
