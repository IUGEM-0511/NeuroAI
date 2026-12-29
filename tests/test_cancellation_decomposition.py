import unittest
import numpy as np
from neuroai.cancellation_decomposition_data import cue_features,NAMES,FIT,FRESH
from neuroai.cancellation_decomposition import arms
class DecompositionTests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(1).normal(0,6,(1800,len(NAMES)))
    def test_disjoint(self):
        self.assertFalse(set(FIT)&set(FRESH))
    def test_boundary(self):
        self.assertIsNone(cue_features(self.x,500,200,1000))
        self.assertIsNone(cue_features(self.x,500,0,550))
    def test_future_samples_irrelevant(self):
        a=cue_features(self.x,500,0,1000);x=self.x.copy();x[602:]=50000
        b=cue_features(x,500,0,1000)
        for u,v in zip(a,b):np.testing.assert_allclose(u,v)
    def test_true_flat_channel_rejected(self):
        self.x[:,12]=1
        self.assertIsNone(cue_features(self.x,500,0,1000))
    def test_shapes(self):
        v,b=cue_features(self.x,500,0,1000)
        x=arms(v[None],b[None],np.zeros((1,5)))
        self.assertEqual(x["joint"].shape,(1,31))
        self.assertTrue(np.isfinite(x["joint"]).all())
    def test_midline_not_in_lateral_contrast(self):
        v=np.zeros((1,3,13));v[:,-1,12]=99;b=np.zeros((1,4,12,4))
        self.assertEqual(arms(v,b,np.zeros((1,5)))["slow"][0,-1],0)
    def test_response_slow_guard(self):
        from neuroai.cancellation_decomposition_data import response_slow
        a=response_slow(self.x,800,0,1200)
        x=self.x.copy();x[774:]=80000
        np.testing.assert_allclose(a,response_slow(x,800,0,1200))
        self.assertIsNone(response_slow(self.x,800,600,1200))
