"""Per-episode KV cache tests. No external weights, rendering or network."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from coforobo.policy import kv_cache
from coforobo.policy.dense_student import STREAM_SCHEMA, DenseStudent, StreamingStudent, load_dense
from coforobo.policy.visual_student import MEMORY
from experiments.student.fit import history_indices


class StreamTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1281)
        n = MEMORY*2+2
        self.v = torch.randn(n,192,817)
        self.s = torch.randn(n,2255)

    @torch.inference_mode()
    def test_padding_eviction_and_equivalence(self):
        h = history_indices(torch.zeros(len(self.v),dtype=torch.long))
        for cls in (DenseStudent,StreamingStudent):
            model = cls().eval()
            stream = model.stream()
            for i,window in enumerate(h):
                out = stream.step(self.v[i:i+1],self.s[i:i+1])
                expected = model(self.v[window][None],self.s[window][None])
                torch.testing.assert_close(out,expected,rtol=0.,atol=2.e-6)
            self.assertEqual(len(stream.images),3)
            self.assertEqual(len(stream.body),3 if cls==StreamingStudent else 0)
            for entry in [*stream.images,*stream.body]:
                storage = entry.storage
                assert storage is not None
                self.assertEqual(storage.shape[1],MEMORY)
                self.assertFalse(storage.requires_grad)
            # The cache belongs to one rollout, never to the model checkpoint.
            self.assertFalse(any('cache' in name for name in model.state_dict()))
            stream.reset()
            self.assertIsNone(stream.motors)
            self.assertTrue(all(c.storage is None for c in [*stream.images,*stream.body]))
            torch.testing.assert_close(stream.step(self.v[:1],self.s[:1]),
                                       model(self.v[h[0]][None],self.s[h[0]][None]),rtol=0.,atol=2.e-6)

    def test_one_projection_per_new_observation(self):
        model = StreamingStudent().eval()
        stream = model.stream()
        with patch.object(kv_cache,'_project_kv',wraps=kv_cache._project_kv) as project:
            for i in range(3):
                stream.step(self.v[i:i+1],self.s[i:i+1])
                self.assertEqual([call.args[1].shape for call in project.call_args_list],
                                 [(1,384,128),(1,4,128)]*3)
                project.reset_mock()
                if i==0:
                    buffers = [c.storage for c in [*stream.images,*stream.body]]
                for entry,buffer in zip([*stream.images,*stream.body],buffers,strict=True):
                    self.assertIs(entry.storage,buffer)

    def test_episode_and_batch_isolation(self):
        model = StreamingStudent()
        with self.assertRaises(RuntimeError):
            model.stream()
        model.eval()
        batch,one,two = model.stream(),model.stream(),model.stream()
        for i in range(0,8,2):
            v,s = self.v[i:i+2],self.s[i:i+2]
            ref = torch.cat([one.step(v[:1],s[:1]),two.step(v[1:],s[1:])])
            torch.testing.assert_close(batch.step(v,s),ref,atol=2.e-6,rtol=0.)
        with self.assertRaises(ValueError):
            batch.step(self.v[:1],self.s[:1])
        with self.assertRaises(ValueError):
            batch.step(self.v[:2,None],self.s[:2,None])
        batch.reset()
        self.assertEqual(batch.step(self.v[:1],self.s[:1]).shape,(1,15,90))
        model.train()
        with self.assertRaises(RuntimeError):
            batch.step(self.v[:1],self.s[:1])

    def test_train_and_reload_stream_model(self):
        model = StreamingStudent()
        v,s = self.v[:MEMORY][None],self.s[:MEMORY][None]
        loss = model(v,s).square().mean()
        loss.backward()
        for name,param in model.named_parameters():
            grad = param.grad
            assert grad is not None,name
            self.assertTrue(torch.isfinite(grad).all(),name)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            torch.save(dict(schema=STREAM_SCHEMA,student=model.state_dict()),path)
            restored = load_dense(path,'cpu')
            self.assertIsInstance(restored,StreamingStudent)
            with torch.inference_mode():
                torch.testing.assert_close(model.eval()(v,s),restored(v,s),atol=0.,rtol=0.)
