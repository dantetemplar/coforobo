"""CPU-only checks for native-grid attention and modality isolation."""
from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

import torch

from coforobo.perception.stereopatch import StereoPatch
from coforobo.policy.dense_student import SCHEMA, DenseStudent, load_dense
from experiments.student.fit import history_indices


class DenseTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(261219)
        self.model = DenseStudent().eval()
        self.v = torch.randn(1,8,192,817)
        self.v[...,816] = 1.
        self.s = torch.randn(1,8,2255)

    def test_attention_memory(self):
        model = self.model
        self.assertFalse(any(isinstance(m,StereoPatch) for m in model.modules()))
        self.assertEqual(list(inspect.signature(model.forward).parameters),['vision','sensors'])
        seen = []
        def capture(_,args):
            seen.append((tuple(args[0].shape),tuple(args[1].shape)))
        for layer in model.decoder.layers:
            layer.multihead_attn.register_forward_pre_hook(capture)
        pred = model(self.v,self.s)
        self.assertEqual(pred.shape,(1,15,90))
        self.assertEqual(seen,[((1,47,128),(1,3072,128))]*3)
        pred.square().mean().backward()
        for key in ('rgb','depth','proprio','tactile','previous'):
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum()>0
                                for p in getattr(model,key).parameters()))
        with self.assertRaises(ValueError):
            model(self.v[:,:,:20],self.s)
        with self.assertRaises(ValueError):
            model(self.v[:,:7],self.s[:,:7])

    def test_modality_boundaries(self):
        v = self.v[0]
        sensors = self.s[0]
        with torch.inference_mode():
            images = self.model.image_tokens(v)
            self.assertEqual(images.shape,(8,384,128))
            for k,offset in [(0,0),(384,192)]:
                x = v.clone()
                x[0,131,k] += 1.
                changed = (images!=self.model.image_tokens(x)).any(dim=-1).nonzero()
                self.assertEqual(changed.tolist(),[[0,131+offset]])
            v[:,:,816] = 0.
            ref = self.model.image_tokens(v)
            v[:,:,768:816] += 10.
            torch.testing.assert_close(ref,self.model.image_tokens(v),rtol=0.,atol=0.)
            motor = self.model.motor_tokens(sensors)
            self.assertEqual(motor.shape,(8,4,128))
            for i,k in enumerate([154,155,188,2210]):
                x = sensors.clone()
                x[0,k] += 1.
                changed = (motor!=self.model.motor_tokens(x)).any(dim=-1).nonzero()
                self.assertEqual(changed.tolist(),[[0,i]])

    def test_causal_gather_and_checkpoint(self):
        h = history_indices(torch.zeros(8,dtype=torch.long))
        self.assertEqual(h[2].tolist(),[0,0,0,0,0,0,1,2])
        with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
            v,s = self.v[0],self.s[0]
            idx = h[2:3]
            pred = self.model(v[idx],s[idx])
            v[3:] = 10.
            s[3:] = -10.
            actual = self.model.decode(self.model.image_tokens(v)[idx],self.model.motor_tokens(s)[idx])
            torch.testing.assert_close(pred,actual)
            path = Path(tmp)/'model.pt'
            torch.save(dict(schema=SCHEMA,student=self.model.state_dict()),path)
            restored = load_dense(path,'cpu')
            torch.testing.assert_close(pred,restored(v[idx],s[idx]),rtol=0.,atol=0.)
            torch.save(dict(schema='scene-transformer-07',student=self.model.state_dict()),path)
            with self.assertRaises(ValueError):
                load_dense(path,'cpu')
