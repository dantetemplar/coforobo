"""Run in the station extra of the pinned mjlab environment, not the native reference."""
from __future__ import annotations

import os
import unittest
from copy import deepcopy
from unittest.mock import patch

import mujoco as mj
import numpy as np

from coforobo.env.bare import BareCell, BareStation
from coforobo.physics import SplitStep, Worlds, backend
from coforobo.policy.pickup_bc import park


class PhysicsSelection(unittest.TestCase):
    def test_explicit_engine(self):
        with patch.dict(os.environ, COFOROBO_SIM='unknown'):
            with self.assertRaises(ValueError):
                backend()
        with patch.dict(os.environ, COFOROBO_SIM='mjlab'):
            self.assertEqual(SplitStep().name,'mjlab')
        self.assertEqual(SplitStep('native').name,'native')


@unittest.skipUnless(os.environ.get('COFOROBO_SIM')=='mjlab','requires the mjlab station runtime')
class MjlabStation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.domain = BareStation.draw(17950000)
        cls.model, cls.bed = cls.domain.build(fixed=True)
        cls.initial = park(cls.model)

    def test_split_contact_and_material(self):
        cell = BareCell(self.domain,self.model,self.bed,self.initial)
        for _ in range(12):
            self.assertIsNone(cell.step(self.initial))
        sim = cell.physics.sim
        assert sim is not None
        self.assertEqual(sim.num_envs,1)
        self.assertAlmostEqual(sim.mj_model.opt.timestep,.001)
        self.assertEqual(sim.mj_model.opt.impratio,self.model.opt.impratio)
        self.assertEqual(sim.mj_model.opt.cone,self.model.opt.cone)
        self.assertGreater(cell.data.ncon,0)
        self.assertGreater(cell.trace['mat_n'][-1],0.)
        self.assertTrue(np.isfinite(cell.bus.last_tau).all())
        self.assertEqual(cell.bus.last_touch.shape,(2,33))
        # Contact adhesion is not initialized by MJWarp 3.11's get_data_into.
        address = sim.wp_data.contact.efc_address.numpy()
        forces = sim.wp_data.efc.force.numpy()[0]
        for i in range(cell.data.ncon):
            contact = cell.data.contact[i]
            force = np.empty(6)
            mj.mj_contactForce(self.model,cell.data,i,force)
            np.testing.assert_array_equal(contact.geom,[contact.geom1,contact.geom2])
            if address[i,0]>=0:
                self.assertAlmostEqual(force[0],forces[address[i,0]],places=5)
        self.assertIsNone(deepcopy(cell.physics).sim)
        with self.assertRaises(RuntimeError):
            cell.physics.finish(cell.model,cell.data)
        # Force activation of the real bed geometry and check model invalidation.
        cell.powder.initial[:] = -.01
        cell.powder.apply(cell.model,1.)
        cell.physics.begin(cell.model,cell.data)
        assert cell.physics.sim is not None
        self.assertIsNot(cell.physics.sim,sim)
        np.testing.assert_array_equal(cell.physics.sim.wp_model.geom_contype.numpy(),cell.model.geom_contype)
        basket = cell.model.body('basket')
        basket.mass[0] += .005
        cell.physics.begin(cell.model,cell.data)
        self.assertAlmostEqual(cell.physics.sim.wp_model.body_mass.numpy()[0,basket.id],basket.mass.item(),places=6)

    def test_batched_reset_and_applied_force(self):
        m,_ = self.domain.build(fixed=True)
        worlds = Worlds(m,2)
        state = np.tile(np.r_[0.,m.qpos0,np.zeros(m.nv)],(2,1))
        pos = m.jnt_qposadr[m.actuator_trnid[:,0]]
        state[:,1+pos] = self.initial[pos]
        command = np.zeros((2,6,m.nu+6*m.nbody))
        command[:,:,:m.nu] = self.initial[pos]
        a, packets = worlds.rollout(state,command)
        np.testing.assert_allclose(a[0],a[1],atol=1e-5)
        self.assertEqual(packets.shape,(2,6,m.nsensordata))
        command[1,:,m.nu+6*m.body('basket').id+2] = 10.
        perturbed,_ = worlds.rollout(state,command)
        np.testing.assert_allclose(a[0],perturbed[0],atol=1e-5)
        self.assertGreater(np.max(np.abs(perturbed[0]-perturbed[1])),1e-4)
        again,_ = worlds.rollout(state,command[:,:,:m.nu])
        np.testing.assert_allclose(a,again,atol=1e-5)
        with self.assertRaises(ValueError):
            worlds.rollout(state,command[:,:,:m.nu-1])
        command[1,0,0] = np.nan
        with self.assertRaises(ValueError):
            worlds.rollout(state,command)
