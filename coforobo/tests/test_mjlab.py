"""Run in the station extra of the pinned mjlab environment, not the native reference."""
from __future__ import annotations

import os
import unittest
from copy import deepcopy
from unittest.mock import patch

import mujoco as mj
import numpy as np

from coforobo.env.bare import BareCell, BareStation
from coforobo.physics import SplitStep, Worlds, backend, device_name
from coforobo.policy.pickup_bc import park


class PhysicsSelection(unittest.TestCase):
    def test_default_gpu_no_implicit_fallback(self):
        with patch.dict(os.environ,clear=True):
            self.assertEqual(SplitStep().name,'mjlab')
            self.assertEqual(device_name(),'cuda:0')
        with patch.dict(os.environ,COFOROBO_DEVICE='auto'):
            with self.assertRaises(ValueError):
                device_name()

    def test_contact_normal_comparison(self):
        from coforobo.scripts.contact_parity import _add, _manifold, _normal_report
        ref = np.array([[-.001,-.002]])
        native,warp = _manifold(ref),_manifold(ref)
        lookup = {(2,3):0,(4,5):1}
        x,y = np.eye(3)[:2]
        _add(native,lookup,0,(2,3),-.001,x)
        _add(native,lookup,0,(4,5),-.002,y)
        _add(warp,lookup,0,(2,3),-.0005,y)  # shallower point, not the normal to compare
        _add(warp,lookup,0,(3,2),-.001,-x)
        _add(warp,lookup,0,(4,5),-.002,-y)  # actual flipped normal, not swapped IDs
        _add(warp,lookup,0,(4,5),.01,y)
        report = _normal_report(native,warp)
        self.assertEqual(report['count_mismatches'],1)
        self.assertEqual(report['max_deg'],180.)
        self.assertEqual(report['above_one_deg'],1)
        self.assertEqual(report['mean_abs_depth_um'],0.)
        warp[2][0,0] = 0
        with self.assertRaises(ValueError):
            _normal_report(native,warp)

    def test_explicit_engine(self):
        with patch.dict(os.environ, COFOROBO_SIM='unknown'):
            with self.assertRaises(ValueError):
                backend()
        with patch.dict(os.environ, COFOROBO_SIM='mjlab'):
            self.assertEqual(SplitStep().name,'mjlab')
        self.assertEqual(SplitStep('native').name,'native')
        self.assertEqual(SplitStep('native').provenance()['engine'],'native')


@unittest.skipUnless(backend()=='mjlab','explicit native reference run')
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
        self.assertEqual(cell.physics.provenance()['mujoco_warp'],'4.1.0')
        self.assertEqual(cell.physics.provenance()['device'],str(sim.wp_device))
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
        if sim.use_cuda_graph:
            from coforobo.physics import _PinnedExport
            with cell.physics.wp.ScopedDevice(sim.wp_device):
                pinned = _PinnedExport(cell.physics.wp,cell.physics._export)
                host = mj.MjData(self.model)
                cell.physics.mw.get_data_into(host,self.model,pinned.fetch())
                for name in ('qpos','qvel','sensordata','efc_force','qfrc_bias','xmat','geom_xpos'):
                    np.testing.assert_array_equal(getattr(host,name),getattr(cell.data,name),err_msg=name)
                np.testing.assert_array_equal(host.contact.geom,cell.data.contact.geom)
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

    @unittest.skipUnless(device_name().startswith('cuda'),'CUDA pinned teacher mirror')
    def test_teacher_reads_same_solver_output(self):
        from coforobo.batched_step import _Group

        model,bed = self.domain.build()
        goal = park(model)
        cells = [BareCell(self.domain,model,deepcopy(bed),goal) for _ in range(2)]
        group = _Group([model,model],teacher_io=True)
        sim = group.sim
        assert sim is not None
        compact = group.teacher_io
        assert compact is not None
        reference = mj.MjData(model)
        with group.wp.ScopedDevice(sim.wp_device):
            for tick in range(10):
                hosts = [cell.data for cell in cells]
                hosts[1].xfrc_applied[model.body('basket').id,0] = tick*.1
                compact.begin(hosts)
                for i,d in enumerate(hosts):
                    np.testing.assert_array_equal(d.sensordata,sim.wp_data.sensordata.numpy()[i])
                    d.ctrl[:] = goal[cells[i].pos]
                touch = compact.finish(group.models,hosts).copy()
                for i,d in enumerate(hosts):
                    group._read_finish(group.mw,group._export,model,reference,i)
                    for key in ('qpos','qvel','qacc_warmstart','sensordata','xpos','xmat','geom_xpos',
                                'site_xpos','ctrl','xfrc_applied','qfrc_applied'):
                        np.testing.assert_array_equal(getattr(d,key),getattr(reference,key),err_msg=key)
                    for key in ('geom','dim','pos','dist','frame','exclude','adhesion','friction'):
                        np.testing.assert_array_equal(getattr(d.contact,key),getattr(reference.contact,key))
                    for j in range(d.ncon):
                        a,b = np.empty(6),np.empty(6)
                        mj.mj_contactForce(model,d,j,a)
                        mj.mj_contactForce(model,reference,j,b)
                        np.testing.assert_array_equal(a,b)
                np.testing.assert_allclose(touch,group.skin.projection.project().numpy().reshape(2,2,33),atol=1e-5)

    def test_cooperative_teacher_worlds(self):
        from coforobo_h2 import drives

        from coforobo.batched_step import run_lockstep

        def trial(i,lane):
            cfg = BareStation.draw(17950000+i)
            model,bed = cfg.build()
            drives.apply(model)
            goal = park(model)
            cell = BareCell(cfg,model,bed,goal)
            cell.physics = lane
            cell.data.xfrc_applied[model.body('basket').id,0] = i
            rows = []
            for tick in range(10-i*3):
                if tick==3:
                    model.body('basket').mass[0] += .001*i
                self.assertIsNone(cell.step(goal))
                rows.append((cell.data.qpos.copy(),cell.data.geom_xpos.copy(),
                             cell.physics.tactile(cell.skin,cell.data).copy(),cell.data.ncon))
            return rows

        results = run_lockstep(trial,[0,1])
        self.assertEqual(results[0][1],{2:7,1:3})
        self.assertEqual(results[1][1],{2:7})
        for i,(rows,_) in enumerate(results):
            single = trial(i,SplitStep())
            for (q,geom,touch,n),(q0,geom0,touch0,n0) in zip(rows,single,strict=True):
                np.testing.assert_allclose(q,q0,atol=2e-5,rtol=0)
                np.testing.assert_allclose(geom,geom0,atol=2e-5,rtol=0)
                np.testing.assert_allclose(touch,touch0,atol=.05,rtol=0)
                self.assertEqual(n,n0)

    def test_batched_restore_and_collision_regroup(self):
        from coforobo.batched_step import run_lockstep
        from coforobo.teacher.branch import RunState, _capture, _restore

        def branch(index,lane):
            model,bed = self.domain.build(fixed=True)
            goal = park(model)
            run = RunState(model,BareCell(self.domain,model,bed,goal))
            run.cell.physics = lane
            self.assertIsNone(run.cell.step(goal))
            snapshot = _capture(run)
            if index:
                # Force a different collision mask for one physical tick.
                model.geom('spout').contype[0] = 4
            self.assertIsNone(run.cell.step(goal))
            _restore(run,snapshot)
            self.assertIs(run.cell.physics,lane)
            self.assertIsNone(run.cell.step(goal))
            return run.cell.data.qpos.copy()

        results = run_lockstep(branch,[0,1])
        self.assertEqual([w for _,w in results],[{2:2,1:1}]*2)
        np.testing.assert_allclose(results[0][0],results[1][0],atol=2e-6)

    def test_batched_tactile_projection(self):
        from coforobo.control.dex3 import WarpSkin
        m,_ = self.domain.build(fixed=True)
        worlds = Worlds(m,2)
        skin = WarpSkin(worlds.sim,prefix='')
        d = worlds.sim.wp_data
        g,(body,patch) = next(iter(skin.by_geom.items()))
        other = next(i for i in range(m.ngeom) if i not in skin.by_geom)
        # Two worlds share one contact buffer. Reverse contact order in world 1.
        def upload(target, index, values):
            host = target.numpy().copy()
            host[index] = values
            target.assign(host)
        upload(d.nacon,0,2)
        upload(d.contact.worldid,slice(2),[0,1])
        upload(d.contact.geom,slice(2),[[g,other],[other,g]])
        upload(d.contact.efc_address,(slice(2),0),0)
        upload(d.efc.force,(slice(None),0),[4.,7.])
        upload(d.xpos,(slice(None),body),[0.,0.,0.])
        upload(d.xquat,(slice(None),body),[1.,0.,0.,0.])
        upload(d.contact.pos,slice(2),patch.centers[0])
        upload(d.contact.frame,(slice(2),0),[patch.normals[0],-patch.normals[0]])
        expected = np.zeros((2,2,33))
        for i,load in enumerate((4.,7.)):
            patch.deposit(expected[i],patch.centers[0],patch.normals[0],np.asarray(load))
        worlds.wp.synchronize_device(worlds.sim.wp_device)
        values = skin.tensor()
        worlds.wp.synchronize_device(worlds.sim.wp_device)
        np.testing.assert_allclose(values.cpu().numpy(),skin.readout(expected),atol=1e-5)
        upload(d.nacon,0,0)
        values = skin.tensor()
        worlds.wp.synchronize_device(worlds.sim.wp_device)
        self.assertFalse(values.any())

    def test_device_feedback_latch_and_reset(self):
        import torch

        from coforobo.control.proprio import SensorBus
        m,_ = self.domain.build(fixed=True)
        worlds = Worlds(m,2)
        bus = SensorBus(m)
        initial = worlds.qpos.new_tensor(np.r_[0.,self.initial,np.zeros(m.nv)]).repeat(2,1)
        pos = m.jnt_qposadr[m.actuator_trnid[:,0]]
        control = worlds.ctrl.new_tensor(self.initial[pos].clip(*m.actuator_ctrlrange.T)).repeat(2,1)
        ref,_ = worlds.rollout_tensors(initial,control[:,None,:].expand(-1,4,-1))
        seen = []

        def policy(q,dq,tau,imu,touch):
            self.assertEqual(q.shape,dq.shape)
            self.assertEqual(tuple(touch.shape),(2,2,33))
            seen.append((tau.clone(),imu.clone(),touch.clone()))
            return control

        for _ in range(2):
            seen.clear()
            actual,packet = worlds.rollout_policy(initial,policy,4)
            torch.testing.assert_close(actual,ref,atol=1e-5,rtol=1e-5)
            self.assertEqual(len(seen),4)
            self.assertFalse(seen[0][0].any() or seen[0][2].any())
            np.testing.assert_allclose(seen[0][1][0,:,7:].cpu().numpy(),bus.last_acc,atol=1e-6)
            np.testing.assert_array_equal(seen[1][0].cpu().numpy(),packet[:,0].cpu().numpy()[:,bus.tau])

    def test_box_face_support(self):
        """An interior cylinder, its separated control, and a box edge miss."""
        import mujoco_warp as mw
        import warp as wp

        from coforobo.physics import check_capacity
        if 'collision_convex_sha256' not in SplitStep().provenance():
            self.skipTest('Optional analytic collision overlay')
        m = mj.MjModel.from_xml_string('''<mujoco><worldbody>
          <geom type="box" size=".17 .127 .002"/>
          <body><freejoint/><geom type="cylinder" size=".0275 .000325" mass=".38"/></body>
          </worldbody></mujoco>''')
        poses = np.tile(m.qpos0,(4,1)).astype('f')
        poses[:,2] = [.00231,.00234,.00231,.00231]
        poses[2,0] = .21
        poses[3,0] = .175
        with wp.ScopedDevice(device_name()):
            model = mw.put_model(m)
            data = mw.make_data(m,nworld=4,nconmax=16,njmax=64)
            data.qpos.assign(poses)
            mw.fwd_kinematics(model,data)
            mw.collision(model,data)
            check_capacity(data)
            n = int(data.nacon.numpy()[0])
            c = data.contact
            ids = c.worldid.numpy()[:n]
            self.assertEqual(set(ids),{0,3})
            mask = ids==0
            np.testing.assert_allclose(c.dist.numpy()[:n][mask],-.000015,atol=2e-9)
            signs = np.where(c.geom.numpy()[:n][mask,0]==0,1.,-1.)
            np.testing.assert_allclose(c.frame.numpy()[:n][mask,0,2]*signs,1.)
            self.assertLess(float(c.pos.numpy()[:n][ids==3,0].max()),.170001)

    def test_rail_contact_orientation(self):
        """Turn2 15672 (CUDA) and 15674 (CPU): tight depth, opposite normal."""
        import mujoco_warp as mw
        import warp as wp

        from coforobo.physics import check_capacity, simulation
        m,_ = self.domain.build()
        rail,basket = m.geom('fork_b').id,m.geom('basket_base').id
        # Isolate the original cylinder/mesh without reconstructing the robot's
        # joint pose. Float32 world transforms are the inputs to narrowphase.
        other = np.ones(m.ngeom,bool)
        other[[rail,basket]] = False
        m.geom_contype[other] = m.geom_conaffinity[other] = 0
        sim = simulation(m,2,render_only=True)
        d = sim.wp_data
        with wp.ScopedDevice(sim.wp_device):
            pos = d.geom_xpos.numpy().copy()
            quat = d.geom_xquat.numpy().copy()
            pos[:,rail] = [.4220053553581238,.24646608531475067,1.15910005569458]
            quat[:,rail] = [0,.7071067690849304,0,.7071067690849304]
            pos[:,basket] = [[.41363203525543213,.26715287566185,1.161383032798767],
                             [.4136320650577545,.26715287566185,1.1613829135894775]]
            quat[:,basket] = [[.9798434376716614,-.00039307301631197333,-.0022124340757727623,-.19975464046001434],
                              [.9798433184623718,-.00039658162859268486,-.002212457824498415,-.19975502789020538]]
            d.geom_xpos.assign(pos)
            d.geom_xquat.assign(quat)
            mw.collision(sim.wp_model,d)
            check_capacity(d)
            n = int(d.nacon.numpy()[0])
            c = d.contact
            for i,depth in enumerate([10.3495267,10.3343040]):
                mask = c.worldid.numpy()[:n]==i
                geoms = c.geom.numpy()[:n][mask]
                self.assertEqual(len(geoms),3)
                self.assertTrue(np.all(np.sort(geoms,axis=1)==sorted([rail,basket])))
                sign = np.where(geoms[:,0]==rail,1.,-1.)
                self.assertTrue(np.all(c.frame.numpy()[:n][mask,0,2]*sign>.99999))
                self.assertAlmostEqual(-1e6*float(c.dist.numpy()[:n][mask].min()),depth,delta=.01)

    def test_batched_reset_and_applied_force(self):
        m,_ = self.domain.build(fixed=True)
        worlds = Worlds(m,2)
        state = np.tile(np.r_[0.,m.qpos0,np.zeros(m.nv)],(2,1))
        pos = m.jnt_qposadr[m.actuator_trnid[:,0]]
        state[:,1+pos] = self.initial[pos]
        command = np.zeros((2,6,m.nu+6*m.nbody))
        command[:,:,:m.nu] = self.initial[pos]
        a, packets = worlds.rollout(state,command)
        import torch
        inputs = [torch.as_tensor(x,device=worlds.qpos.device,dtype=torch.float32) for x in (state,command)]
        states, sensors = worlds.rollout_tensors(*inputs)
        self.assertEqual(states.device,worlds.qpos.device)
        self.assertEqual(sensors.device,worlds.qpos.device)
        np.testing.assert_allclose(states.cpu().numpy(),a,atol=1e-5)
        with self.assertRaises(ValueError):
            worlds.rollout_tensors(inputs[0].double(),inputs[1])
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
