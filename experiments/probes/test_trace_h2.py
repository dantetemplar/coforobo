"""Short TRACE interface checks, no remote artifacts or robot hardware required."""
import unittest
from collections import deque

import numpy as np

from experiments.probes.trace_h2 import DEFAULT, ORDER, decoder_input, encoder_input, motion


class TraceContract(unittest.TestCase):
    def test_dds_and_reference_slices(self):
        np.testing.assert_array_equal(np.sort(ORDER),np.arange(29))
        self.assertEqual(ORDER[[11,12,13,14,17,18,27,28]].tolist(),[15,22,5,11,4,10,21,28])
        q = np.arange(450).reshape(10,45)
        for branch,selector,width,offset in [('h2',0,1751,590),('g1',3,1751,590),
                                              ('original',0,1762,601),('v1_1',0,1751,584)]:
            x = encoder_input(q,-q,np.eye(3),branch)
            self.assertEqual(x.shape,(width,))
            self.assertEqual(x[0],selector)
            np.testing.assert_array_equal(x[4:294],q[:,ORDER].ravel())
            np.testing.assert_array_equal(x[294:584],-q[:,ORDER].ravel())
            np.testing.assert_array_equal(x[offset:offset+60],np.tile([1,0,0,1,0,0],10))

    def test_history_blocks_and_eviction(self):
        history = deque(maxlen=10)
        q = np.zeros(45)
        q[ORDER] = DEFAULT
        for i in range(13):
            x = decoder_input(np.full(64,i),history,q+i,np.full(45,i+10),np.full(3,i+20),
                              np.full(3,i+30),np.full(29,i+40))
            self.assertEqual(x.shape,(994,))
            np.testing.assert_array_equal(x[:64],i)
            stamps = np.maximum(0,i+np.arange(-9,1))
            for k,width,bias in [(64,3,20),(94,29,0),(384,29,10),(674,29,40),(964,3,30)]:
                np.testing.assert_allclose(x[k:k+width*10],np.repeat(stamps+bias,width),atol=1.e-12)

    def test_measured_trajectory_interpolation(self):
        q = np.arange(105*45,dtype=float).reshape(-1,45)
        ref = motion(q)
        np.testing.assert_array_equal(ref[::5],q[:101])
        np.testing.assert_allclose(ref[1],q[0]*.8+q[1]*.2)
