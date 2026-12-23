"""No downloads, no model artifact or private dataset required."""
import unittest
import numpy as np
from neuroai import cognitive_intent as c
from neuroai import cognitive_data as d
from neuroai import cognitive_benchmark as b
from neuroai import cognitive_diverse as v
from neuroai import cross_day as cd

class CognitiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.t=c.Threshold(.6,.7,.8)
    def test_projection_agreement_with_direct_covariance(self):
        rng=np.random.default_rng(42);w=rng.normal(size=(6,9,375))
        q=cd.covariance(w)
        np.testing.assert_allclose(c.central(q),c.cov(w[:,c.IDX,:]),atol=1e-12)
    def test_trace_normalized(self):
        x=c.cov(np.random.default_rng(2).normal(size=(3,3,375)))
        np.testing.assert_allclose(np.trace(x,axis1=-2,axis2=-1).sum(-1),1)
    def test_shape_reject(self):
        with self.assertRaises(ValueError):c.central(np.zeros((2,4,3,3)))
    def test_causal_fast(self):
        z,ordinary,fast=c.fuse([.85,.85,.50],[.6,.6,.9],[1,1,1],[3,3.5,4],self.t)
        self.assertEqual(z.tolist(),[False,True,False]);self.assertEqual(fast.tolist(),[False,True,False])
        self.assertFalse(ordinary.any())
    def test_ordinary_independent(self):
        z,_,_=c.fuse([.65],[.71],[1],[3],self.t);self.assertTrue(z[0])
    def test_bad_frame_resets(self):
        z,_,_=c.fuse([.85]*3,[.6]*3,[1,0,1],[3,3.5,4],self.t);self.assertFalse(z.any())
    def test_gap_resets(self):
        z,_,_=c.fuse([.85]*2,[.6]*2,[1,1],[3,4],self.t);self.assertFalse(z.any())
    def test_nan_resets(self):
        z,_,_=c.fuse([.85,np.nan,.85],[.6]*3,[1,1,1],[3,3.5,4],self.t);self.assertFalse(z.any())
    def test_bad_long_fails_closed(self):
        z,_,_=c.fuse([.9,.9],[np.nan,.6],[1,1],[3,3.5],self.t);self.assertFalse(z.any())
    def test_invalid_probability_fails_closed(self):
        z,_,_=c.fuse([1.1,.9],[.9,.6],[1,1],[3,3.5],self.t);self.assertFalse(z.any())
    def test_order_reject(self):
        with self.assertRaises(ValueError):c.fuse([.7,.7],[.7,.7],[1,1],[3,3],self.t)
    def test_threshold_order_reject(self):
        with self.assertRaises(ValueError):c.Threshold(.8,.6,.7)
    def test_all_abstain(self):
        z,*_=c.fuse(np.ones(5),np.ones(5),np.ones(5),np.arange(5)*.5,c.Threshold(1.01,1.01,1.01));self.assertFalse(z.any())
    def test_future_invariance(self):
        rng=np.random.default_rng(1);s=rng.random(20);l=rng.random(20);ok=rng.random(20)>.1;t=3+np.arange(20)*.5
        z,*_=c.fuse(s,l,ok,t,self.t);a,*_=c.fuse(s[:9],l[:9],ok[:9],t[:9],self.t);np.testing.assert_array_equal(z[:9],a)
    def test_empty_evidence(self):
        z,*_=c.fuse([],[],[],[],self.t);self.assertEqual(len(z),0)
    def test_episode_mask_does_not_join(self):
        self.assertEqual(c.episode_count([1,1,1],[3,3.5,4],[1,0,1]),2)
    def test_episode_gap(self):
        self.assertEqual(c.episode_count([1,1],[3,5]),2)
    def test_short_long_shapes(self):
        a=c.cov(np.random.default_rng(1).normal(size=(10,3,375)));x,y=c.window_features(a.reshape(5,2,4,3,3))
        self.assertEqual(x.shape,(5,32));self.assertEqual(y.shape,(5,64))
    def test_grouped_fit_and_predict(self):
        rng=np.random.default_rng(27);x=rng.normal(size=(30,5));y=np.array([0,1]*15);g=np.repeat(["a","b","c"],10);m=c.Head(x,y,g)
        z=m.score(x);self.assertTrue(np.isfinite(z).all() and ((0<=z)&(z<=1)).all())
    def test_fit_requires_both_classes(self):
        with self.assertRaises(ValueError):c.Head(np.ones((4,3)),np.zeros(4),["a","b","c","d"])
    def test_quality_invalid(self):
        a=np.zeros((3,1000));cov,ok=d.chunks(a,np.array([0,125]),250);self.assertFalse(ok.any());self.assertTrue(np.isnan(cov).all())
    def test_event_label_short_causal(self):
        t=np.array([1.,1.5,2.,2.5,3.,3.5,4.]);e=[dict(trial_type="mi",onset=1.,duration=3.)]
        y,trial,on=d.event_labels(t,e,{"mi":3},1.5)
        self.assertEqual(y.tolist(),[-1,-1,-1,3,3,3,3]);self.assertTrue(np.isnan(on[0]))
        y,*_=d.event_labels(t,e,{"mi":3},3);self.assertEqual(y.tolist(),[-1,-1,-1,-1,-1,-1,3])
    def test_event_overlap_reject(self):
        e=[dict(trial_type="mi",onset=0.,duration=4.)]*2
        with self.assertRaises(ValueError):d.event_labels(np.array([3.0]),e,{"mi":3},3.)
    def test_attention_masks_targets_and_response(self):
        e=[dict(trial_type="event",onset=0,duration=1,response_time="n/a"),
           dict(trial_type="target",onset=10,duration=1,response_time="n/a"),
           dict(trial_type="event",onset=20,duration=1,response_time=.2),
           dict(trial_type="event",onset=30,duration=1,response_time="n/a")]
        q=d.attention_mask(np.array([2.,4.,11.,15.,21.,29.,32.]),e)
        self.assertEqual(q.tolist(),[False,True,False,True,False,True,False])
    def test_score_short_only_not_full_command(self):
        a=np.zeros((1,2,4,3,3));s,l=c.heads_score(None,a,[False]);self.assertTrue(np.isnan(s[0]) and np.isnan(l[0]))
    def test_followup_disjoint_numeric(self):
        self.assertEqual(d.FOLLOWUP["leeuwis_followup"],("leeuwis",12,12))
        self.assertEqual(d.FOLLOWUP["attention_followup"],("attention",10,10))
        self.assertEqual(d.FOLLOWUP["dortmund_followup"],("dortmund",30,10))
    def test_threshold_no_release(self):
        self.assertFalse(b.POLICY["release"]);self.assertFalse(v.POLICY["release"])
    def test_short_label_no_historical_false_cognitive_as_positive(self):
        np.testing.assert_array_equal(b.stage(np.arange(-1,6)),[-1,0,1,1,1,0,0])
if __name__=="__main__":unittest.main()
