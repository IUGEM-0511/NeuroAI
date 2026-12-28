import unittest
import numpy as np
from neuroai import protected_intent as pi, orthogonal_intent as oi
from neuroai import independent_intent as ii
from test_orthogonal_intent_v73 import example

class ProtectedIntentTests(unittest.TestCase):
    def test_band_specific_axes_and_witness_invariance(self):
        train=example(1);held=example(2,2);grid=pi.train_grid(train)
        for h in grid.values():
            check=pi.invariant(held,h.projector)
            self.assertGreater(check["windows"],0)
            self.assertLess(check["max_anchor_error"],1e-10)
            self.assertLess(max(check["max_witness_error"].values()),1e-10)
            for band,w in h.projector.witnesses.items():
                self.assertTrue(np.all(w.direction[np.setdiff1d(np.arange(30),pi.BANDS[band])]==0))
        self.assertGreater(np.linalg.norm(grid[1.].raw(held)-grid[0.].raw(held)),1e-4)
    def test_zero_matches_raw(self):
        p=pi.ProtectedProjection().fit(example());p.strength=0.
        np.testing.assert_allclose(p.raw(example(6)),p.transform(example(6)))
    def test_training_only_negative_regression(self):
        r=example();p=pi.ProtectedProjection().fit(r)
        r["power"][r["y"]==1]+=100
        q=pi.ProtectedProjection().fit(r)
        np.testing.assert_allclose(p.B,q.B)
    def test_frozen_grid_no_mutation(self):
        grid=pi.train_grid(example(1));state={k:v.dump() for k,v in grid.items()}
        h,d=pi.choose(grid,example(2,2))
        h.personal(example(2,2),example(2,2)["y"])
        self.assertEqual(state,{k:v.dump() for k,v in grid.items()})
        self.assertIn(d["strength"],pi.STRENGTHS)
    def test_no_late_trial_influence(self):
        grid=pi.train_grid(example(1));r=example(2,2)
        a,b=pi.trial_partition(r,r["y"])
        _,first=pi.choose(grid,r)
        r["power"][~(a|b)]*=1e4
        _,second=pi.choose(grid,r)
        self.assertEqual(first,second)
    def test_trial_partition_whole(self):
        r=example();r["trial"]//=3
        a,b=pi.trial_partition(r,r["y"],first=3,limit=5)
        self.assertFalse((a&b).any())
        for c in (0,1):
            self.assertEqual(len(np.unique(r["trial"][a&(r["y"]==c)])),3)
            self.assertEqual(len(np.unique(r["trial"][b&(r["y"]==c)])),2)
    def test_missing_calibration_falls_back(self):
        r=example(2);grid=pi.train_grid(example(1));a,b=pi.trial_partition(r,r["y"])
        r["reference"][b]=np.nan
        h,d=pi.choose(grid,r)
        self.assertEqual(d["strength"],0.)
        self.assertEqual(h.strength,0.)
    def test_personal_keeps_anchors_and_shared_witness(self):
        h=pi.train_grid(example(1))[1.]
        c=example(2);hp,_=h.personal(c,c["y"])
        self.assertLess(pi.invariant(example(5),hp.projector)["max_anchor_error"],1e-10)
        self.assertLess(max(pi.invariant(example(5),hp.projector)["max_witness_error"].values()),1e-10)
        self.assertTrue(np.allclose(hp.projector.U.T@hp.projector.U,np.eye(hp.projector.U.shape[1])))
    def test_no_risk_promotion(self):
        np.testing.assert_array_equal(ii.authorize(np.array([1,2]),np.array([1.,1.]),.1,False),[0,0])
    def test_missing_input_not_imputed(self):
        r=example();h=pi.train_grid(r)[1.];r["reference"][0]=np.nan
        self.assertTrue(np.isnan(h.score(r)[0]))
    def test_invalid_strength(self):
        with self.assertRaises(ValueError):pi.ProtectedDetector(.1)

if __name__=="__main__":unittest.main()
