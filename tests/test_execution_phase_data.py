import unittest
import numpy as np
from neuroai.execution_phase_data import CH,PHASE,PRE,window,features,verify

class PhaseTests(unittest.TestCase):
    def test_dc_offsets_and_non_integer_window_edges(self):
        rng=np.random.default_rng(12)
        x=rng.normal(0,10,(len(CH),2500))+10000
        for o in PHASE+PRE:
            v=window(x,1000,o)
            self.assertEqual(v.shape,(len(CH),4))
            self.assertTrue(np.isfinite(v).all())
        x[:,1000:1300]=np.nan
        self.assertIsNone(window(x,1000,PHASE[0]))
    def test_flat_and_out_of_bounds(self):
        x=np.zeros((len(CH),2500))
        self.assertIsNone(window(x,1000,PHASE[0]))
        self.assertIsNone(window(x,0,PRE[0]))
    def test_all_feature_shapes_and_empty(self):
        for f,n in (("central",18),("spatial",9),("frontal",15),("posterior",18),("high_band",17)):
            self.assertEqual(features(np.zeros((4,2,len(CH),4)),f).shape,(4,2,n))
            self.assertEqual(features(np.zeros((0,2,len(CH),4)),f).shape,(0,2,n))
if __name__=="__main__":unittest.main()
