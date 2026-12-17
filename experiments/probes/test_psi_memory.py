import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.probes.psi_memory import BLOCKS, MemoryRead, ObservationMemory


class MemoryTests(unittest.TestCase):
    def test_scales_and_isolation(self):
        m = ObservationMemory()
        grid = torch.zeros(4,4,4,8,requires_grad=True)
        robot = torch.zeros(4,8,requires_grad=True)
        self.assertIsNone(m.read(2))
        m.commit(grid,robot)
        prev = m.read(2)
        self.assertFalse(prev.requires_grad)
        self.assertIsNone(m.read(1))
        self.assertIsNone(ObservationMemory().read(2))
        event = torch.zeros_like(robot)
        event[3,0] = 1.
        image = torch.zeros_like(grid)
        image[0,2:,2:,0] = 1.
        for _ in range(10):
            m.commit(image,event)
        self.assertEqual(prev.count_nonzero(),0)
        saved = m.read(2).clone()
        self.assertEqual(saved[0,3,0],1.)
        self.assertEqual(saved[0,7,0],1.)
        self.assertEqual(m.read(BLOCKS[-1])[0,3,0],0.)
        for _ in range(50):
            m.commit(grid,robot)
        out = m.read(2)
        self.assertEqual(out[0].count_nonzero(),0)
        for i,half in enumerate((1,5,20),1):
            self.assertAlmostEqual(float(out[i,7,0]),(1-2**(-1/half))*2**(-5/half),places=6)
        m.reset()
        self.assertIsNone(m.read(2))

    def test_gates_and_flow_reads(self):
        torch.manual_seed(7)
        m = ObservationMemory()
        m.commit(torch.randn(4,4,4,8),torch.randn(4,8))
        assert m.bank is not None
        old = m.bank.clone()
        attn = SimpleNamespace(add_k_proj=nn.Linear(8,8),add_v_proj=nn.Linear(8,8),
                               norm_added_k=nn.RMSNorm(4))
        block = SimpleNamespace(norm1_obs=lambda x,t:x+t[:,None],attn=attn)
        module = MemoryRead(2)
        q = torch.randn(1,2,34,4)
        base = torch.randn_like(q)
        t = torch.randn(1,8)
        bank = m.read(2)[None]
        y = module(base,q,bank,t,block)
        self.assertTrue(torch.equal(y,base))
        y.square().sum().backward()
        assert module.gate.grad is not None
        self.assertTrue((module.gate.grad.abs()>0).all())
        with torch.no_grad():
            module.gate.fill_(.1)
        self.assertTrue(torch.equal(module(base,q,None,t,block),base))
        self.assertFalse(torch.equal(module(base,q,bank,t,block),base))
        for _ in range(10):
            module(base,q,bank,torch.randn_like(t),block)
        assert m.bank is not None
        self.assertTrue(torch.equal(old,m.bank))

    def test_invalid_inputs(self):
        m = ObservationMemory()
        with self.assertRaises(ValueError):
            m.commit(torch.zeros(4,4,4,8),torch.zeros(3,8))
        with self.assertRaises(ValueError):
            m.commit(torch.zeros(4,4,4,8),torch.zeros(4,8),dt=0.)
