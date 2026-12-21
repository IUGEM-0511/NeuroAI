import unittest
import numpy as np
from neuroai.command_data import CHANNELS, WINDOW
from neuroai.transfer_model import (fit_alignment, align, windows_to_features,
                                    fit_aligned_pool, fit_aligned_ensemble, TransferClassifier)
from neuroai.transfer_benchmark import source_ids, METHODS


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(11)
        x=rng.normal(size=(60,len(CHANNELS),WINDOW))
        y=np.tile(np.arange(5),12)
        # Synthetic class effects, solely for exercising implementation.
        for i in range(5):
            x[y==i,i]*=2
        cls.x=x
        cls.y=y
        cls.f=windows_to_features(x)
        cls.other=windows_to_features(x*np.linspace(.5,2,len(CHANNELS))[None,:,None])
        cls.m=fit_aligned_pool([(cls.f,y,cls.f),(cls.other,y,cls.other)])

    def test_whitening(self):
        z,p=align(self.f,fit_alignment(self.f))
        expected=np.broadcast_to(np.eye(len(CHANNELS)),z.mean(0).shape)
        np.testing.assert_allclose(z.mean(0),expected,rtol=1e-4,atol=1e-4)
        np.testing.assert_allclose(p.mean(0),0,atol=1e-6)
        self.assertTrue(np.isfinite(z).all())

    def test_reference_minimum(self):
        with self.assertRaises(ValueError):
            fit_alignment(tuple(x[:29] for x in self.f))

    def test_held_person_out(self):
        rows=[{"subject":i} for i in range(1,10)]
        self.assertEqual(source_ids(rows,4),[1,2,3,5,6,7,8,9])
        with self.assertRaises(ValueError):source_ids(rows[:-1],4)
        with self.assertRaises(ValueError):source_ids(rows,10)
        self.assertEqual(len(set(METHODS)),9)

    def test_classification_only(self):
        c=TransferClassifier.calibrate(self.m,self.x,consent=True)
        p=c.predict(self.x[:3])
        self.assertEqual(p.shape,(3,5))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-9)
        self.assertTrue((p>=0).all())
        self.assertFalse(hasattr(c,'command'))
        personal=TransferClassifier.calibrate(self.m,self.x,self.x,self.y,consent=True)
        q=personal.predict(self.x[:3])
        np.testing.assert_allclose(q.sum(1),1,atol=1e-9)
        self.assertFalse(np.allclose(p,q))

    def test_consent_and_invalid_input(self):
        with self.assertRaises(ValueError):TransferClassifier.calibrate(self.m,self.x)
        with self.assertRaises(ValueError):TransferClassifier.calibrate(self.m,self.x,self.x,consent=True)
        with self.assertRaises(ValueError):TransferClassifier.calibrate(self.m,self.x,self.x,self.y[:-1],consent=True)
        c=TransferClassifier.calibrate(self.m,self.x,consent=True)
        for invalid in (self.x[:1,:3],np.zeros((1,17,375)),self.x[:1]*1e8,
                        np.full((1,17,375),np.nan)):
            with self.assertRaises(ValueError):c.predict(invalid)

    def test_ensemble(self):
        models=fit_aligned_ensemble([(self.f,self.y,self.f),(self.other,self.y,self.other)])
        c=TransferClassifier.calibrate(models,self.x,consent=True)
        models_individual=[TransferClassifier.calibrate(m,self.x,consent=True) for m in models]
        np.testing.assert_allclose(c.predict(self.x[:3]),
                                   np.mean([m.predict(self.x[:3]) for m in models_individual],axis=0))
        personal=TransferClassifier.calibrate(models,self.x,self.x,self.y,consent=True)
        np.testing.assert_allclose(personal.predict(self.x[:3]).sum(1),1,atol=1e-9)

    def test_labels_required(self):
        with self.assertRaises(ValueError):
            fit_aligned_pool([(self.f,self.y,self.f)])
        with self.assertRaises(ValueError):
            fit_aligned_ensemble([(self.f,self.y[:-1],self.f),(self.other,self.y,self.other)])


if __name__=="__main__":
    unittest.main()
