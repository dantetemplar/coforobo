"""Small deterministic tests without downloads or the local dataset."""
import unittest

import numpy as np
import torch

from experiments.probes.psi_flow import flow_batch, ports, update, velocity
from experiments.probes.psi_report import compare
from experiments.probes.psi_transfer import HEADER, MANIFEST, SPLIT, examples, readout, ridge


def fixture():
    # Miniature 1-head blocks with the released tensor names.
    w = {'state_pos':torch.zeros(1,1,64),'action_proj_in.dec_pos':torch.randn(30,64)}
    def linear(name,din,dout):
        w[name+'.weight'] = torch.randn(dout,din)/din**.5
        w[name+'.bias'] = torch.zeros(dout)
    for name,d in [('text',768),('timestep',256)]:
        linear('time_ins_embed.'+name+'_embedder.linear_1',d,64)
        linear('time_ins_embed.'+name+'_embedder.linear_2',64,64)
    for i in range(12):
        p = f'transformer_blocks.{i}.'
        linear(p+'norm1_act.linear',64,384)
        for name in ['q','k','v','out.0']:
            linear(p+'attn.to_'+name,64,64)
        for name in ['q','k']:
            w[p+'attn.norm_'+name+'.weight'] = torch.ones(64)
        linear(p+'ff_act.net.0.proj',64,256)
        linear(p+'ff_act.net.2',256,64)
    linear('action_proj_out.adaLN_modulation.1',64,128)
    return w


class PsiTransfer(unittest.TestCase):
    def test_delivery_is_causal(self):
        y = np.arange(800)[:,None]*np.ones((1,45))
        for lag in (30,32,39):
            x,target = examples(y[:80],y,-y,lag,np.array([0,5]))
            prev = (lag+9)//10-1
            self.assertEqual(x.shape,(2,90))
            self.assertEqual(target.shape,(2,30,90))
            np.testing.assert_array_equal(x[:,45],[prev,prev+50])
            np.testing.assert_array_equal(target[0,:,0],np.arange(1,31))
            np.testing.assert_array_equal(target[1,:,45],-prev-50-np.arange(1,31))
            altered = y.copy()
            altered[prev+1:] += 1
            other,_ = examples(y[:80],altered,-altered,lag,np.array([0]))
            np.testing.assert_array_equal(x[:1],other)
        with self.assertRaises(ValueError):
            examples(y[:80],y,-y,37,np.array([79]))

    def test_validation_labels_unused(self):
        torch.manual_seed(9)
        z,y = torch.randn(7,3,12),torch.randn(7,3,5)
        pred = readout(z,y,5)
        y[5:] = torch.nan
        torch.testing.assert_close(pred,readout(z,y,5))
        torch.testing.assert_close(ridge(z[:5,0],torch.ones(5,2),z[5:,0]),torch.ones(2,2))

    def test_report_requires_paired_scenes(self):
        def receipt(name,value):
            base = dict(by_scene=[1.]*9,mae_mrad=1.)
            scores = dict(hold=base,mean=base,linear=base)
            scores[name] = dict(by_scene=[value]*9,mae_mrad=value)
            return dict(variant=name,header=HEADER,split=SPLIT,manifest=MANIFEST,
                        rows=['scene'],seed=8,scores=scores)
        a,b = receipt('pretrained',.8),receipt('scrambled',.9)
        self.assertEqual(compare(a,b,['scene'],8)['pairs']['scrambled']['wins'],9)
        b['rows'] = ['different']
        with self.assertRaises(ValueError):
            compare(a,b,['scene'],8)

    def test_flow_and_gradients(self):
        torch.manual_seed(13)
        x,y = torch.randn(2,90),torch.randn(2,30,90)
        noise,sigma = torch.randn_like(y),torch.tensor([0.,1.])
        noisy,target = flow_batch(y,noise,sigma)
        torch.testing.assert_close(noisy[0],y[0])
        torch.testing.assert_close(noisy[1],noise[1])
        torch.testing.assert_close(noisy-sigma[:,None,None]*target,y)
        w,m = fixture(),ports(64)
        pred = velocity(w,m,x,noisy,sigma)
        self.assertEqual(pred.shape,y.shape)
        torch.testing.assert_close(pred[:1],velocity(w,m,x[:1],noisy[:1],sigma[:1]))
        opt = torch.optim.AdamW(m.parameters(),lr=1.e-4)
        update(w,m,opt,x,y,noise,sigma)
        self.assertTrue(all(v.grad is None for v in w.values()))
        self.assertFalse(torch.equal(pred,velocity(w,m,x,noisy,sigma)))
