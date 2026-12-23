import unittest
import numpy as np
from neuroai import personal_cognition as pc
from neuroai import personal_cognition_data as d
from neuroai import personal_cognition_benchmark as b

class PersonalCognitionTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(43)
        self.x=self.rng.normal(size=(60,6));self.y=np.repeat([0,4,5],20);self.x[20:40]+=2;self.x[40:]+=4
        self.p=pc.Profile.fit(self.x,self.y,(0,4,5))
    def test_profile_state_count(self):self.assertEqual(self.p.counts,(20,20,20))
    def test_missing_state_fails_closed(self):
        with self.assertRaises(ValueError):pc.Profile.fit(self.x,self.y,(0,4,7))
    def test_no_rest_fails(self):
        with self.assertRaises(ValueError):pc.Profile.fit(self.x,self.y,(4,5))
    def test_low_sample_fails(self):
        with self.assertRaises(ValueError):pc.Profile.fit(self.x,self.y,(0,4,5),min_windows=21)
    def test_bad_values_fail(self):
        x=self.x.copy();x[0,0]=np.nan
        with self.assertRaises(ValueError):pc.Profile.fit(x,self.y,(0,4,5))
    def test_rest_relative(self):
        v=self.p.transform(self.p.centers[[0]],"rest_ref");np.testing.assert_allclose(v,0)
    def test_multistate_nearest(self):
        v=self.p.transform(self.p.centers[[1]],"multi_ref");self.assertTrue(np.allclose(v[:,6:12],0));self.assertEqual(v[0,13],0)
    def test_shared_unchanged(self):np.testing.assert_array_equal(self.p.transform(self.x,"shared"),self.x)
    def test_transform_shape(self):self.assertEqual(self.p.transform(self.x,"personal").shape,(60,15))
    def test_transform_does_not_modify_profile(self):
        before=self.p.centers.copy();self.p.transform(self.x*3,"multi_ref");np.testing.assert_array_equal(self.p.centers,before)
    def test_transform_invalid(self):
        with self.assertRaises(ValueError):self.p.transform(np.ones((2,5)),"shared")
    def test_transform_clip(self):self.assertTrue(np.max(np.abs(self.p.transform(self.x*1e7,"rest_ref")))<=8)
    def test_direction_physical_montage(self):
        ix=pc.spatial_indices("shin_a");self.assertTrue(np.all(ix>=0) and np.all(ix<4*(2*30+2*9)));self.assertTrue(len(ix)<4*(2*30+2*9))
        self.assertNotIn("C3",d.SHIN);self.assertIn("FCC3h",d.SHIN)
    def test_direction_generic_unsupported(self):
        with self.assertRaises(ValueError):pc.direction_features(np.ones((2,360)),None,"proteus","shared")
    def test_head_balanced_fit(self):
        y=np.repeat([0,1,2,4],15);m=pc.Head(self.x,y,np.repeat(["a","b"],30));s=m.score(self.x)
        self.assertTrue(np.all(np.isfinite(s)&(s>=0)&(s<=1)))
    def test_direction_uses_only_hands(self):
        y=np.repeat([0,1,2,4],15);m=pc.Head(self.x,y,np.repeat(["a","b"],30),True);self.assertEqual(len(m.score(self.x)),60)
    def test_direction_requires_both_hands(self):
        with self.assertRaises(ValueError):pc.Head(self.x,np.repeat([0,1,4],20),np.repeat(["a","b"],30),True)
    def test_persist_two(self):np.testing.assert_array_equal(pc.persisting([1,1,0,1,1],[2,2.5,3,3.5,4]),[False,True,False,False,True])
    def test_persist_gap(self):self.assertFalse(pc.persisting([1,1],[2,3]).any())
    def test_persist_on_bad_axis(self):
        with self.assertRaises(ValueError):pc.persisting([1,1],[2,2])
    def test_hand_independent_motion_gate(self):
        a,h=pc.decisions([.2,.2,.2],[.99,.99,.99],[1,1,1],[2,2.5,3],.7,.7);self.assertFalse(a.any());self.assertTrue((h==-1).all())
    def test_hand_needs_agreement(self):
        a,h=pc.decisions([.8]*5,[.99,.99,.01,.01,.01],[1]*5,[2,2.5,3,3.5,4],.7,.7)
        self.assertEqual(h.tolist(),[-1,-1,-1,1,1])
    def test_invalid_resets(self):
        a,h=pc.decisions([.8,.8,np.nan,.8],[.99]*4,[1]*4,[2,2.5,3,3.5],.7,.7);self.assertEqual(a.tolist(),[False,True,False,False]);self.assertTrue((h==-1).all())
    def test_motion_abstain(self):
        a,h=pc.decisions(np.ones(4),np.ones(4),[1]*4,[2,2.5,3,3.5],1.01,1.01);self.assertFalse(a.any())
    def test_no_direction_for_generic(self):
        a,h=pc.decisions([.9]*3,None,[1]*3,[2,2.5,3],.7,.7);self.assertTrue(a[1]);self.assertTrue((h==-1).all())
    def test_future_invariance(self):
        a=np.arange(10)/10;d=np.ones(10)*.9;end=2+np.arange(10)*.5
        x,y=pc.decisions(a,d,np.ones(10),end,.5,.7);u,v=pc.decisions(a[:7],d[:7],np.ones(7),end[:7],.5,.7)
        np.testing.assert_array_equal(x[:7],u);np.testing.assert_array_equal(y[:7],v)
    def test_spectral_feature_shape(self):
        x=self.rng.normal(size=(3,30,400));f=d.features(x,200,d.SHIN,d.PAIRS["shin_a"]);self.assertEqual(f.shape,(3,4*(60+18)));self.assertTrue(np.isfinite(f).all())
    def test_event_causality_shin(self):
        e=[dict(onset=1.,duration=10,trial_type="left_hand",sample=200),dict(onset=20.,duration=10,trial_type="right_hand",sample=4000)]
        y,_,_=d.label_shin(np.array([2.,3.,10.,12.,22.]),e,"0imagery");self.assertEqual(y.tolist(),[-1,1,1,-1,2])
    def test_bad_shin_labels(self):
        with self.assertRaises(ValueError):d.label_shin(np.array([2.]),[dict(trial_type="foo")],"0imagery")
    def test_cmx_nback_target_exclusion(self):
        e=[dict(onset=25,trial_type="start")]+[dict(onset=t,trial_type="target") for t in range(35,205,10)]+[dict(onset=205,trial_type="trigger")]
        end=np.array([10.,29.,35.,36.,38.,39.]);y,_,_=d.label_cmx(end,e,"nback")
        self.assertEqual(y.tolist(),[0,7,-1,-1,-1,7])
    def test_metric_direction_wrong_any(self):
        r=dict(y=np.array([1,1,1,4]),end=np.array([2.,2.5,3.,3.5]),trial=np.array([1,1,1,2]),ok=np.ones(4,bool))
        m=b.record_metrics(r,np.ones(4,bool),np.array([1,2,-1,2]))
        self.assertEqual(m["1"]["correct_first"],1);self.assertEqual(m["1"]["wrong_any"],1);self.assertEqual(m["4"]["hand_trials"],1)
    def test_budget_fail_negative(self):
        m={"4":dict(hit=2,trials=10,active=2,frames=100,episodes_per_hour=1,wrong_any=0)}
        self.assertFalse(b.passes(m))
    def test_budget_fail_direction(self):
        m={"1":dict(hit=2,trials=10,active=2,frames=100,episodes_per_hour=1,wrong_any=1)}
        self.assertFalse(b.passes(m))
    def test_missing_calibration_keeps_audit_participant(self):
        rows=[dict(person="sub-1",domain="shin_a",session=t,task=t,x=np.zeros((3,312)),y=np.array([0,4,1]),ok=np.full(3,t=="2imagery"),end=np.array([2.,2.5,3.]),trial=np.arange(3),on=np.zeros(3)) for t in ("0imagery","1arithmetic","2imagery")]
        people=pc.profiles(rows,"shin_a");self.assertIsNone(people["sub-1"][0]);self.assertEqual(len(people["sub-1"][2]),1)
        class Stub:
            def score(self,x):return np.full(len(x),.9)
        shared=pc.predict(people,"shin_a",["sub-1"],"shared",(Stub(),None))[0]
        personal=pc.predict(people,"shin_a",["sub-1"],"personal",(Stub(),None))[0]
        self.assertTrue(shared["ok"].all());self.assertTrue(np.isfinite(shared["motion"]).all())
        self.assertFalse(personal["ok"].any());self.assertTrue(np.isnan(personal["motion"]).all())
        np.testing.assert_array_equal(personal["y"],shared["y"])
    def test_budget_never_promotes(self):self.assertFalse(b.POLICY["release"])
if __name__=="__main__":unittest.main()
