"""Short regression tests; no training records or external services required."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from coforobo.policy.motor_field import MotorField, polynomial, register
from experiments.student.grasp_eval import audit
from experiments.student.grasp_fit import regress
from experiments.student.grasp_report import load


class FieldTests(unittest.TestCase):
    def test_registration(self):
        image=np.random.default_rng(42).integers(0,255,(100,100),dtype=np.uint8)
        image=cv2.GaussianBlur(image,(7,7),2.)
        moved=np.roll(image,(1,-2),axis=(0,1))
        code,quality=register([moved]*2,[(50,50)]*2,[image[4:-4,4:-4]]*2)
        self.assertGreater(quality,.95)
        np.testing.assert_allclose(code,[-2.,1.,0.],atol=.12)

    def test_state_query_is_not_a_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            keys=np.zeros((10,2,2,45))
            keys[0,1,1,:]=1.
            goals=np.zeros((10,2,10,45))
            goals[0,1,:,:]=.01
            template=np.random.default_rng(7).integers(0,255,(92,92),dtype=np.uint8)
            common: dict=dict(order=np.arange(45),mean=np.zeros(3),scale=np.ones(3),
                        centers=np.array([[46,46]]*2),templates=np.stack([template]*2))
            for k in (slice(None),slice(None,None,-1)):
                np.savez(path,**common,keys=keys[:,k],goals=goals[:,k])
                model=MotorField(path)
                with self.assertRaises(RuntimeError):
                    model.act(np.zeros(45),np.zeros(45))
                model.observe([template]*2)
                a=model.act(np.zeros(45),np.zeros(45))
                b=model.act(np.zeros(45),np.ones(45))
                np.testing.assert_array_equal(a,model.act(np.zeros(45),np.zeros(45)))
                self.assertGreater(abs(b-a).max(),.009)

    def test_memory_and_coupling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            template=np.random.default_rng(9).integers(0,255,(92,92),dtype=np.uint8)
            keys=np.zeros((10,2,3,45))
            keys[0,1,2,:]=1.  # second key: the command 2 decisions ago was 1
            goals=np.zeros((10,2,10,45))
            goals[0,1]=.5
            coupling=np.zeros((2,7,7))
            coupling[0]=np.eye(7)*2.
            np.savez(path,order=np.arange(45),mean=np.zeros(3),scale=np.ones(3),centers=np.array([[46,46]]*2),
                     templates=np.stack([template]*2),keys=keys,goals=goals,lags=np.array([2]),
                     coupling=coupling,coupling_from=np.arange(17,24),coupling_to=np.arange(31,38))
            model=MotorField(path)
            model.observe([template]*2)
            first=model.act(np.ones(45),np.zeros(45))
            model.act(np.zeros(45),np.zeros(45))
            model.act(np.zeros(45),np.zeros(45))
            later=model.act(np.zeros(45),np.zeros(45))
            # Same instantaneous command, different own-command history.
            np.testing.assert_allclose(first[:,:31],.5)
            np.testing.assert_allclose(later[:,:31],0.)
            sensed=np.zeros(45)
            sensed[17:24]=.01
            fresh=MotorField(path)
            fresh.observe([template]*2)
            out=fresh.act(np.zeros(45),sensed)
            np.testing.assert_allclose(out[:,31:38],.02,atol=1.e-6)
            np.testing.assert_array_equal(out[:,:31],0.)

    def test_centring_converges_without_changing_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz'
            template=np.random.default_rng(3).integers(0,255,(92,92),dtype=np.uint8)
            keys=np.zeros((10,1,2,45))
            jr=np.zeros((1,6,7))
            jr[0,:6,:6]=np.eye(6)
            jl=np.zeros((1,6,7))
            jl[0,1,0]=1.
            np.savez(path,order=np.arange(45),mean=np.zeros(3),scale=np.ones(3),centers=np.array([[46,46]]*2),
                     templates=np.stack([template]*2),keys=keys,goals=np.zeros((10,1,10,45)),
                     center_R=np.zeros((10,1,6)),center_T=np.array([[.03,0,0,0,0,0]]),
                     center_Jl=jl,center_Jr=jr,center_mask=np.ones(1))
            model=MotorField(path)
            model.observe([template]*2)
            sensed=np.zeros(45)
            sensed[17]=.01  # left arm displaced along a coupled axis
            for _ in range(60):
                out=model.act(model.offset.copy(),sensed)
                sensed[31:38]=out[-1,31:38]  # ideal servo, must not feed back
            self.assertAlmostEqual(float(out[-1,31]),.03/1.05,places=4)
            self.assertAlmostEqual(float(out[-1,32]),-.01/1.05,places=4)
            self.assertLess(float(np.max(np.abs(out[-1,33:38]))),1.e-9)
            self.assertEqual(model.nearest,0)

    def test_regression(self):
        x=polynomial(np.random.default_rng(71).normal(size=(43,3)))
        y=np.stack([x[:,0],x[:,1],x[:,2]],axis=1)
        coef=regress(x,y,reg=0.)
        np.testing.assert_allclose(x@coef,y,atol=1.e-10)
        plan=load('grasp04')
        seeds=plan['freshA']+plan['freshB']+load('dose04')['fresh']
        self.assertEqual(len(set(seeds)),60)
        self.assertTrue(min(seeds)>=1_300_000_000)

    def test_audit_no_free_or_brief_lift(self):
        n=400
        q=np.zeros((n,60))
        q[:,-11]=1.
        q[100:,-12]=.116
        grip=np.ones((n,3))
        grip[:50]=0.
        trace=dict(qpos=q,grip_n=grip,mat_n=np.zeros(n),fork_n=np.zeros(n),handle_mat_n=np.zeros(n))
        cell=SimpleNamespace(trace=trace,picked=True)
        self.assertTrue(audit(cell,None,n)['passed'])
        self.assertFalse(audit(cell,'collision',n)['passed'])
        grip[101,1]=.5
        self.assertFalse(audit(cell,None,n)['passed'])
        grip[101,1]=1.
        q[160,-12]=.11
        self.assertFalse(audit(cell,None,n)['passed'])
