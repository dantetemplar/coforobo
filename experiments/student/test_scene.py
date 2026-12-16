"""CPU checks for Transformer-only execution and scene interventions."""
from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import torch

from coforobo.perception.stereopatch import StereoPatch
from coforobo.policy.scene_student import SCHEMAS, SceneStudent, SpatialMLP, load_scene, pack_patches
from experiments.student.fit import history_indices
from experiments.student.scene_fit import metrics, owners, spatial
from experiments.student.vision_intervention import intervene


class SceneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(281)
        n = 3*64
        self.data = dict(vision=torch.randn(n,20,817),sensors=torch.randn(n,2255),
                         valid=torch.ones(n,15,dtype=torch.bool),target=torch.randn(n,15,90),
                         history=history_indices((torch.arange(n)//64)*64))
        self.model = SceneStudent().eval()

    def test_persistent_memory_and_live_modalities(self):
        model,d = self.model,self.data
        self.assertEqual(list(inspect.signature(model.forward).parameters),['vision','sensors','first'])
        spatial(model,d)
        ix = d['history'][21:23]
        v,s,first = d['vision'][ix],d['sensors'][ix],d['vision'][[0,64]]
        with torch.no_grad():
            with self.assertRaises(ValueError):
                model(v,s)
            pred = model(v,s,first)
            self.assertEqual(pred.shape,(2,15,90))
            for other in (model(v,s,first.flip(0)),model(v.flip(0),s,first),model(v,s.flip(0),first)):
                self.assertGreater(float((pred-other).abs().max()),1.e-6)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'model.pt'
                torch.save(dict(schema='scene-transformer-07',student=model.state_dict()),path)
                fresh = load_scene(path,'cpu')
                torch.testing.assert_close(pred,fresh(v,s,first),rtol=0.,atol=0.)
                torch.save(dict(schema='drive03',student=model.state_dict()),path)
                with self.assertRaises(ValueError):
                    load_scene(path,'cpu')

    def test_no_stereopatch_shares_initialization_and_roundtrips(self):
        torch.manual_seed(261219)
        base = SceneStudent()
        sample = torch.rand(3)
        torch.manual_seed(261219)
        flat = SceneStudent(flat=True).eval()
        torch.testing.assert_close(torch.rand(3),sample,rtol=0.,atol=0.)
        self.assertFalse(any(isinstance(m,StereoPatch) for m in flat.modules()))
        self.assertIsInstance(flat.fusion,SpatialMLP)
        reference = base.state_dict()
        for name,value in flat.state_dict().items():
            if not name.startswith('fusion.'):
                torch.testing.assert_close(value,reference[name],rtol=0.,atol=0.)
        d = self.data
        h = d['history'][8:10]
        v,s,first = d['vision'][h],d['sensors'][h],d['vision'][:2]
        pred = flat(v,s,first)
        for start,end in [(0,384),(384,768)]:
            changed = v.clone()
            changed[:,:,:,start:end] = 0.
            self.assertFalse(torch.allclose(pred,flat(changed,s,first)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'flat.pt'
            torch.save(dict(schema='scene-transformer-07-flat',student=flat.state_dict()),path)
            restored = load_scene(path,'cpu')
            torch.testing.assert_close(restored(v,s,first),pred,rtol=0.,atol=0.)

    def test_direct_packing_preserves_every_valid_cell(self):
        v = self.data['vision'][:2].clone()
        v[:,:,816] = 1.
        v[:,4,816] = 0.
        packed = pack_patches(v)
        self.assertEqual(packed.shape,(2,140,128))
        cells = packed.reshape(2,20,896)
        v[:,4,768:816] = 0.
        torch.testing.assert_close(cells[:,:,:817],v,rtol=0.,atol=0.)
        self.assertEqual(cells[:,:,817:].count_nonzero().item(),0)

    def test_remove_fusion_without_replacement(self):
        d = self.data
        h = d['history'][21:23]
        v,s,first = d['vision'][h],d['sensors'][h],d['vision'][[0,64]]
        with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
            for mode in ('first','direct'):
                model = SceneStudent(mode=mode).eval()
                spatial(model,d)
                self.assertFalse(hasattr(model,'fusion'))
                self.assertFalse(any(isinstance(m,(StereoPatch,SpatialMLP)) for m in model.modules()))
                pred = model(v,s,first)
                self.assertFalse(torch.allclose(pred,model(v,s,first.flip(0))))
                for start,stop in [(0,384),(384,768)]:
                    changed = v.clone()
                    changed[:,:,:,start:stop] = 0.
                    self.assertEqual(torch.equal(pred,model(changed,s,first)),mode=='first')
                path = Path(tmp)/(mode+'.pt')
                torch.save(dict(schema=SCHEMAS[mode],student=model.state_dict()),path)
                restored = load_scene(path,'cpu')
                torch.testing.assert_close(pred,restored(v,s,first),rtol=0.,atol=0.)
                scores = metrics(restored,d,separate=True)
                self.assertEqual(scores['live_change']==0.,mode=='first')
                self.assertEqual(scores['fused_rmse'] is None,mode=='first')

    def test_direct_swap_keeps_sensor_history(self):
        d = self.data
        d['vision'][:] = d['vision'][:64].repeat(3,1,1)
        model = SceneStudent(mode='direct')
        scores = metrics(model,d,separate=True)
        self.assertLess(scores['live_change'],.001)

    def test_live_and_first_frame_interventions_are_distinct(self):
        model,d = self.model,self.data
        scores = metrics(model,d,separate=True)
        self.assertEqual(scores['first_change'],0.)  # unfitted zero projection
        self.assertGreater(scores['live_change'],0.)
        spatial(model,d)
        d['vision'][:] = d['vision'][:64].repeat(3,1,1)
        scores = metrics(model,d,separate=True)
        # Batched GEMM rounds identical rows differently at the tail (<1 µrad).
        self.assertLess(scores['live_change'],.001)
        self.assertLess(scores['first_change'],.001)

    def test_scene_projection_and_validation_are_separate(self):
        model,d = self.model,self.data
        self.assertEqual(owners(d)[[0,63,64,127,128]].tolist(),[0,0,1,1,2])
        spatial(model,d)
        before = {k:v.clone() for k,v in model.state_dict().items()}
        result = metrics(model,d)
        self.assertEqual(result['n'],183)
        for k,v in model.state_dict().items():
            torch.testing.assert_close(v,before[k])
        # No later pixel is read by the static projection.
        first = model.scene(d['vision'][[0,64,128]])
        d['vision'][1:64].zero_()
        spatial(model,d)
        torch.testing.assert_close(first,model.scene(d['vision'][[0,64,128]]))

    def test_paired_intervention_does_not_replace_motor_features(self):
        with torch.inference_mode():
            self.data['vision'].zero_()
            result = intervene(self.model,self.data,torch.tensor([0,64,128]),61)
            self.assertEqual(result['scene_image']['common']['change'],0.)
            self.assertGreater(result['scene_motor']['common']['change'],0.)
