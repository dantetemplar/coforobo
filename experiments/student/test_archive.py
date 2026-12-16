"""Deterministic CPU checks for multi-scale memory and the exact 50/50 budget."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from coforobo.policy.consolidation import (
    CONTEXT,
    IMAGE_COUNTS,
    SLOTS,
    history_weights,
)
from coforobo.policy.dense_student import ARCHIVE_SCHEMA, ArchiveStudent, load_dense
from coforobo.policy.visual_student import KNOTS, MEMORY


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(909)
        self.model = ArchiveStudent().eval()
        self.v = torch.randn(2,42,192,817)
        self.s = torch.randn(2,42,2255)

    def test_equal_budget_and_channel_separation(self):
        self.assertEqual(sum(IMAGE_COUNTS),256)
        self.assertEqual(CONTEXT,256)
        model = self.model
        base = self.s[:,0]
        ref = model.motor_tokens(base)
        self.assertEqual(ref.shape,(2,8,128))
        for i,col in enumerate((0,45,90,135,145,155,188,2210)):
            x = base.clone()
            x[0,col] += 1.
            changed = (ref!=model.motor_tokens(x)).any(dim=-1).nonzero()
            self.assertEqual(changed.tolist(),[[0,i]])
        widths = []
        for layer in model.decoder.layers:
            layer.self_attn.register_forward_pre_hook(lambda _,args:widths.append(args[1].size(1)-KNOTS))
            layer.multihead_attn.register_forward_pre_hook(lambda _,args:widths.append(args[1].size(1)))
        model(self.v[:,:1],self.s[:,:1])
        self.assertEqual(widths,[256,256]*3)

    def test_order_and_no_future(self):
        weights = history_weights(self.s)
        self.assertEqual(weights.shape,(2,42,31,42))
        torch.testing.assert_close(weights.sum(-1),torch.ones(2,42,31))
        for i in range(42):
            if i:
                self.assertEqual(weights[:,i,:,i:].count_nonzero().item(),0)
        for i in range(1,MEMORY):
            self.assertTrue((weights[:,-1,-i,-i-1]==1.).all())
        with torch.no_grad():
            before = self.model.sequence(self.v,self.s,weights)
            self.v[:,36:] = -100.
            self.s[:,36:] = 10.
            after = self.model.sequence(self.v,self.s)
            torch.testing.assert_close(before[:,:36],after[:,:36],rtol=0.,atol=2.e-6)

    @torch.inference_mode()
    def test_full_and_streaming_agree_after_merges(self):
        expected = self.model.sequence(self.v,self.s)
        stream = self.model.stream()
        for i in range(42):
            pred = stream.step(self.v[:,i],self.s[:,i])
            torch.testing.assert_close(pred,expected[:,i],rtol=0.,atol=2.e-6)
            for entry in [*stream.images,*stream.body]:
                storage = entry.storage
                assert storage is not None
                self.assertEqual(storage.numel(),2*256*2*128)
        counts = stream.bank.counts
        assert counts is not None
        self.assertEqual(counts.shape,(2,SLOTS))
        self.assertTrue((counts.sum(1)==42).all())
        self.assertTrue((counts[:,-MEMORY:]==1).all())
        stream.reset()
        self.assertIsNone(stream.bank.counts)
        torch.testing.assert_close(stream.step(self.v[:,0],self.s[:,0]),expected[:,0],rtol=0.,atol=2.e-6)

    def test_gradients_and_checkpoint(self):
        model = self.model.train()
        loss = model(self.v[:1],self.s[:1]).square().mean()
        loss.backward()
        for name,param in model.named_parameters():
            grad = param.grad
            assert grad is not None,name
            self.assertTrue(torch.isfinite(grad).all(),name)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(dict(schema=ARCHIVE_SCHEMA,student=model.state_dict()),path)
            fresh = load_dense(path,'cpu')
            self.assertIsInstance(fresh,ArchiveStudent)
            with torch.no_grad():
                torch.testing.assert_close(fresh(self.v,self.s),model.eval()(self.v,self.s))
