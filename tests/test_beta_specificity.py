import unittest
import numpy as np
from neuroai.beta_specificity import features
from neuroai.beta_specificity_data import FRESH,phase_windows
from neuroai.suppression_evidence_data import FIT,HELD,NAMES

class BetaSpecificityTests(unittest.TestCase):
    def test_held_cohort_disjoint(self):
        self.assertFalse(set(FRESH)&set(FIT+HELD))
        self.assertEqual(len(FRESH),12)
    def test_beta_does_not_read_other_bands_or_pre_only(self):
        x=np.zeros((2,2,len(NAMES),4));a=np.zeros((2,5))
        x[:,1,:6,2]=2
        f=features(x,a)
        self.assertTrue(np.all(f["central_beta"]==2))
        self.assertTrue(np.all(f["posterior_beta"]==0))
        self.assertTrue(np.all(f["precue_beta"]==0))
        self.assertTrue(np.all(f["central_mu"]==0))
    def test_spatial_contrast(self):
        x=np.zeros((1,2,len(NAMES),4));x[:,1,:6:2,2]=3
        f=features(x,np.zeros((1,5)))["central_beta_contrast"]
        np.testing.assert_allclose(f,[[1.5,3,1.5]])
    def test_phase_respects_next_cue_and_recording(self):
        x=np.random.default_rng(2).normal(0,4,(2000,len(NAMES)))
        self.assertIsNone(phase_windows(x,500,700,800))
        self.assertIsNone(phase_windows(x,100,300,1800))
        z=phase_windows(x,500,700,1800)
        self.assertEqual(z.shape,(2,len(NAMES),4))
        self.assertTrue(np.isfinite(z).all())
