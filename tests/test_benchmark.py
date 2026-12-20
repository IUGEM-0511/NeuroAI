import tempfile
import unittest
from pathlib import Path
import numpy as np
from sklearn.base import clone
from neuroai.benchmark_models import CSP, features, candidate_models, MOTOR_CHANNELS
from neuroai.benchmark import DEV, HOLDOUT, _scores

class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(20,9,321))
        self.y = np.repeat([0,1],10)

    def test_reference_split(self):
        self.assertEqual(len(DEV),15)
        self.assertEqual(len(HOLDOUT),5)
        self.assertFalse(set(DEV)&set(HOLDOUT))

    def test_feature_shapes(self):
        f = features(self.x,160)
        self.assertEqual(f["baseline"].shape,(20,6))
        self.assertEqual(f["spectral"].shape,(20,54))
        self.assertEqual(f["spatial"].shape,self.x.shape)
        for arr in f.values(): self.assertTrue(np.isfinite(arr).all())
        self.assertEqual(len(MOTOR_CHANNELS),9)

    def test_csp_train_only(self):
        c = clone(CSP()).fit(self.x[:15],self.y[:15])
        filters = c.filters_.copy()
        out = c.transform(self.x[15:])
        self.assertEqual(out.shape,(5,4))
        np.testing.assert_array_equal(c.filters_,filters)
        self.assertTrue(np.isfinite(out).all())

    def test_majority_balanced_accuracy(self):
        scores = _scores(np.array([0,1,0,1]),np.zeros(4,dtype=int),np.array([1,1,2,2]))
        self.assertEqual(scores["mean_subject_balanced_accuracy"],.5)
        self.assertEqual(scores["confusion_matrix"],[[2,0],[2,0]])

if __name__ == "__main__": unittest.main()
