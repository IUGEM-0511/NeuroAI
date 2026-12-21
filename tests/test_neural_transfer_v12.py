import unittest
import numpy as np
import torch
from neuroai.neural_transfer import (preprocess,fit_reference,transform,fit_net,scores,
                                     TransferEEGNet,NeuralTransferClassifier,fit_source_model)
from neuroai.neural_transfer_benchmark import METHODS
from neuroai.transfer_benchmark import source_ids


class NeuralTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(12)
        cls.x=rng.normal(size=(50,17,375)).astype(np.float32)
        cls.y=np.tile(np.arange(5),10)
        cls.z=preprocess(cls.x)
        cls.ref=fit_reference(cls.z)
        cls.a=transform(cls.z,cls.ref)
        cls.model=fit_net(cls.a,cls.y,epochs=1,seed=12,batch=32)

    def test_preprocessing_and_reference(self):
        self.assertEqual(self.z.shape,(50,17,188))
        self.assertEqual(self.ref.whitening.shape,(17,17))
        self.assertTrue(np.isfinite(self.a).all())
        np.testing.assert_allclose(transform(self.z[:2],self.ref),self.a[:2],atol=1e-6)
        with self.assertRaises(ValueError):fit_reference(self.z[:29])
        with self.assertRaises(ValueError):fit_reference(np.zeros_like(self.z))

    def test_scores_and_model_shapes(self):
        p=scores(self.model,self.a[:5])
        self.assertEqual(p.shape,(5,5))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        binary=TransferEEGNet(3,2).eval()
        p=scores(binary,preprocess(self.x[:5,:3,:],3))
        self.assertEqual(p.shape,(5,2))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)

    def test_fine_tune_does_not_mutate_source(self):
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        fine=fit_net(self.a,self.y,self.model,epochs=1,seed=9,batch=32)
        self.assertIsNot(fine,self.model)
        self.assertTrue(all(torch.equal(v,self.model.state_dict()[k]) for k,v in before.items()))
        self.assertTrue(any(not torch.equal(v,fine.state_dict()[k]) for k,v in before.items()))

    def test_consent_and_quality(self):
        with self.assertRaises(ValueError):NeuralTransferClassifier.calibrate(self.model,self.x)
        with self.assertRaises(ValueError):NeuralTransferClassifier.calibrate(self.model,self.x,self.x,consent=True)
        c=NeuralTransferClassifier.calibrate(self.model,self.x,consent=True)
        self.assertFalse(hasattr(c,'command'))
        np.testing.assert_allclose(c.predict(self.x[:3]).sum(1),1,atol=1e-6)
        for invalid in (np.zeros((1,17,375)),np.full((1,17,375),np.nan),self.x[:1]*1e8,self.x[:1,:3]):
            with self.assertRaises(ValueError):c.predict(invalid)

    def test_labeled_adaptation_api(self):
        c=NeuralTransferClassifier.calibrate(self.model,self.x,self.x,self.y,consent=True)
        self.assertIsNotNone(c.personalized)
        self.assertEqual(c.predict(self.x[:3]).shape,(3,5))
        with self.assertRaises(ValueError):
            NeuralTransferClassifier.calibrate(self.model,self.x,self.x,self.y[:-1],consent=True)

    def test_source_training_api(self):
        rows=[(self.x,self.y,self.x),(self.x*1.1,self.y,self.x*1.1)]
        with self.assertRaises(ValueError):fit_source_model(rows)
        with self.assertRaises(ValueError):fit_source_model(rows[:1],consent=True)
        m=fit_source_model(rows,consent=True,epochs=1)
        self.assertEqual(scores(m,self.a[:3]).shape,(3,5))

    def test_fixed_folds_and_conditions(self):
        rows=[{"subject":i} for i in range(1,10)]
        self.assertNotIn(4,source_ids(rows,4))
        self.assertEqual(len(set(METHODS)),6)
        with self.assertRaises(ValueError):fit_net(self.a,self.y*0,epochs=1)


if __name__=="__main__":unittest.main()
