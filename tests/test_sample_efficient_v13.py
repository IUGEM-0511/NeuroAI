import unittest
import numpy as np
import torch
from neuroai.sample_efficient import (valid_budget,fit_masked_encoder,fit_weighted,
                                    balanced_weights,SampleEfficientClassifier)
from neuroai.sample_efficient_benchmark import METHODS
from neuroai.transfer_benchmark import source_ids

class SampleEfficientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(13)
        cls.z=rng.normal(size=(80,16)).astype(np.float32)
        cls.y=np.tile(np.arange(5),16)
        cls.x=rng.normal(size=(40,17,375)).astype(np.float32)
        cls.xy=np.tile(np.arange(5),8)

    def test_whole_trial_budget(self):
        labels=[];trials=[]
        for state in range(1,5):
            for i in range(4):
                labels.extend([0,state,state]);trials.extend([10*state+i]*3)
        y=np.array(labels);t=np.array(trials)
        ix=valid_budget(y,t,2,5)
        self.assertEqual(len(np.unique(t[ix])),8)
        self.assertEqual(ix.sum(),24)
        self.assertEqual(set(y[ix]),set(range(5)))
        for tid in np.unique(t[ix]):self.assertTrue(ix[t==tid].all())
        with self.assertRaises(ValueError):valid_budget(y,t,5,5)

    def test_excludes_partial_trial(self):
        y=np.array([1,0,1,0,2,0,3,0,4]);t=np.array([0,1,1,2,2,3,3,4,4])
        ix=valid_budget(y,t,1,5)
        self.assertFalse(ix[0]);self.assertEqual(ix.sum(),8)

    def test_masked_encoder_deterministic(self):
        m=fit_masked_encoder(self.z,epochs=1,seed=13)
        n=fit_masked_encoder(self.z,epochs=1,seed=13)
        z=m.features(self.z[:4])
        self.assertEqual(z.shape,(4,64))
        np.testing.assert_allclose(z,n.features(self.z[:4]),atol=1e-7)
        self.assertTrue(np.isfinite(z).all())
        with self.assertRaises(ValueError):m.features(np.zeros((2,7)))
        with self.assertRaises(ValueError):fit_masked_encoder(self.z[:29])

    def test_weighted_source_only_scaler(self):
        target=self.z[:20]+100;ty=self.y[:20]
        m=fit_weighted(self.z,self.y,target,ty)
        np.testing.assert_allclose(m.scaler.mean_,self.z.mean(0),atol=1e-6)
        p=m.predict(self.z[:4]);self.assertEqual(p.shape,(4,5))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
        with self.assertRaises(ValueError):fit_weighted(self.z,self.y,target,ty[:-1])
        with self.assertRaises(ValueError):fit_weighted(self.z,self.y,target,ty*0)

    def test_domain_weights(self):
        y=np.array([0,0,0,1,2,2,3,4,4])
        w=balanced_weights(y,5,25.)
        for k in range(5):self.assertAlmostEqual(float(w[y==k].sum()),5.)

    def test_classification_only_api(self):
        rows=[(self.x,self.xy,self.x,self.x),(self.x*1.1,self.xy,self.x*1.1,self.x*1.1)]
        with self.assertRaises(ValueError):SampleEfficientClassifier.fit(rows,self.x)
        with self.assertRaises(ValueError):SampleEfficientClassifier.fit(rows[:1],self.x,consent=True)
        c=SampleEfficientClassifier.fit(rows,self.x,self.x,self.xy,consent=True,epochs=1)
        self.assertFalse(hasattr(c,"command"))
        self.assertFalse(hasattr(c,"source_vectors"))
        np.testing.assert_allclose(c.predict(self.x[:3]).sum(1),1,atol=1e-8)
        with self.assertRaises(ValueError):c.predict(np.zeros((1,17,375)))

    def test_held_user_and_methods(self):
        rows=[{"subject":i} for i in range(1,10)]
        self.assertNotIn(4,source_ids(rows,4))
        self.assertEqual(len(set(METHODS)),4)


if __name__=="__main__":unittest.main()
