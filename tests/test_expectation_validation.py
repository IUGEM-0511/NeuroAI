import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from neuroai.expectation_validation import common_cohort,exact_pairs,fit_nuisance,enrich
from neuroai.phase_support import support
from neuroai.self_stop_support import support_mask
class ExpectationTests(unittest.TestCase):
    def test_exact_match_enforces_stratum(self):
        y=np.array([1,0,0,0,0]);t=np.array([[50,5,0,1],[50,6,0,1],[55,6,0,1],[50,55,0,1],[50,6,0,2]])
        e=np.zeros((5,2));scale=StandardScaler().fit(e)
        l,r,d=exact_pairs(y,t,e,scale);self.assertEqual(l.tolist(),[0]);self.assertEqual(r.tolist(),[1])
    def test_no_pairs(self):
        y=np.array([1,0]);t=np.array([[50,5,0,1],[100,6,0,1]])
        e=np.zeros((2,1));l,r,d=exact_pairs(y,t,e,StandardScaler().fit(e));self.assertEqual(len(d),0)
    def test_cohort(self):
        a=lambda i:("successful_stop",{"time":np.array([5,i,0,1])})
        x=common_cohort({"100":[a(1),a(2)],"175":[a(1)]});self.assertEqual(len(x["100"]),1)
    def test_timing_not_in_residual(self):
        rng=np.random.default_rng(3);x={k:rng.normal(size=(10,3)) for k in ("central","precentral","time","emg")};y=np.r_[np.zeros(5),np.ones(5)]
        m=fit_nuisance(x,y);a=enrich(x,m);x["time"]+=1e9;b=enrich(x,m)
        np.testing.assert_array_equal(a["anticipation_residual"],b["anticipation_residual"])
    def test_phase_support_forbids_cross_cue(self):
        rows=[(1,{"time":[-.01,0,0]}),(0,{"time":[.01,0,0]}),(0,{"time":[1,0,0]})]
        self.assertEqual(support(rows)["pairs"]["0.25"],0)
    def test_bracket_requires_both_neighbors(self):
        a=np.array([[10.,9.,11.],[10.,9.,25.]])
        e=np.zeros((6,2));e[2]=100
        scale=StandardScaler().fit(np.array([[0.,0.],[1.,1.]]))
        keep,_,_=support_mask(a,e,scale,1.)
        self.assertEqual(keep.tolist(),[False,False])
    def test_bracket_same_time_motion(self):
        a=np.array([[10.,9.,11.]])
        e=np.zeros((3,2));scale=StandardScaler().fit(e)
        keep,_,_=support_mask(a,e,scale,1.);self.assertTrue(keep[0])
    def test_phase_support_same_phase(self):
        rows=[(1,{"time":[.1,0,0]}),(0,{"time":[.11,0,0]})]
        self.assertEqual(support(rows)["pairs"]["0.05"],1)
if __name__=="__main__":unittest.main()
