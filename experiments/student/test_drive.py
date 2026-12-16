"""Regression checks: action encoding, causal alignment, archive rejection."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from coforobo.policy.visual_student import Student
from experiments.student.aligned_data import example
from experiments.student.drive_fit import correction_batch, knots, load_model, objective
from experiments.student.drive_report import collection, queries, read
from experiments.student.physical import drive_commands


class DriveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_training_seeds_come_from_split(self):
        parts=read(Path(__file__).with_name('split01.json'))
        # The aligned manifest references artifacts, not privileged domain metadata.
        manifest={'train':dict.fromkeys(parts['train'])}
        names=collection(manifest)
        self.assertEqual(len({parts['train'][n]['seed'] for n in names}),8)
        manifest['train'].pop(names[0])
        with self.assertRaises(ValueError):
            collection(manifest)

    def test_alignment(self):
        ticks=torch.tensor([20,120,220])
        desired=torch.arange(425,dtype=torch.float32)[:,None].expand(-1,45)*.0001
        item=dict(ticks=ticks,desired=desired,trim=desired*.01,vision=torch.randn(3,20,817),sensors=torch.randn(3,2255))
        item['sensors'][:,-45:]=desired[ticks-1]
        block=knots(item)
        for i in range(len(ticks)):
            x,y=example(item,i)
            self.assertTrue(torch.equal(y['valid'][19::20],block['valid'][i]))
            target=torch.cat([y['delta'],y['trim']],dim=-1)[19::20]
            self.assertTrue(torch.equal(target,block['target'][i]))
            if i==0:
                c=correction_batch([{**x,'desired':desired[20:320],'trim':item['trim'][20:320]}],device='cpu')
                self.assertTrue(torch.equal(c['target'][0],target))
        item['sensors'][1,-1]=.9
        with self.assertRaises(ValueError):
            knots(item)

    def test_servo_interpolation(self):
        chunk=np.zeros((15,90))
        chunk[0,:45]=.024
        chunk[0,45:]=.04
        chunk[5:]=2.
        limits=np.tile([-1.,1.],(45,1)).T
        positions,trims=zip(*drive_commands(np.zeros(45),np.zeros(45),chunk,limits),strict=True)
        self.assertEqual(len(positions),100)
        np.testing.assert_allclose(positions[19],.024)
        np.testing.assert_allclose(trims[9],.02)
        np.testing.assert_allclose(trims[-1],0.)
        chunk[0]=1.
        moves=list(drive_commands(np.zeros(45),np.zeros(45),chunk,limits))
        self.assertLess(float(abs(np.diff([p for p,t in moves],axis=0)).max()),.004)
        self.assertLessEqual(max(abs(t).max() for p,t in moves),.12)
        chunk[0,0]=np.inf
        with self.assertRaises(ValueError):
            list(drive_commands(np.zeros(45),np.zeros(45),chunk,limits))

    def test_checkpoint_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt'
            model=Student(channels=90)
            torch.save(dict(schema='drive03',student=model.state_dict()),path)
            m=load_model(path,'cpu')
            a=m(torch.randn(1,8,20,817),torch.randn(1,8,2255))
            self.assertEqual(tuple(a.shape),(1,15,90))
            other=a.clone()
            other[:,4:]=123.
            self.assertEqual(float(objective(a,other,torch.arange(15)[None]<4,m.scale).detach()),0.)
            torch.save(dict(schema='legacy'),path)
            with self.assertRaises(ValueError):
                load_model(path,'cpu')
        self.assertEqual(queries({'decisions':22}),[3,10,15,21])
        self.assertEqual(queries({'decisions':6}),[3,5])
