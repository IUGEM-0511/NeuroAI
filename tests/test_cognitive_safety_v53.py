import unittest
import numpy as np
from neuroai import cognitive_safety as s,cognitive_safety_data as d,state_trajectory as t

def row(n=128,mean=0.,seed=53):
    rng=np.random.default_rng(seed)
    return dict(person="fixture",domain="fixture",date=1,run=1,
                posterior=rng.normal(mean,.18,(n,8)),p_ok=np.ones(n,bool),
                power=np.exp(rng.normal(1,.25,(n,12,15))),ok=np.ones(n,bool),
                tick=np.arange(n),y=np.zeros(n,int),phase=np.ones(n,int),trial=np.arange(n)//20)

class CognitiveSafety(unittest.TestCase):
    def setUp(self):
        self.eo=row(mean=-3);self.ec=row(mean=3,seed=54)
        self.router=s.Router({"eo":[self.eo],"ec":[self.ec]})
        self.profile=t.profile({"eo":[self.eo],"ec":[self.ec]})
    def test_disjoint_physical_sites(self):
        self.assertTrue(set(d.POST).isdisjoint(t.CHANNELS))
        self.assertTrue(set(d.REDUCED).isdisjoint(t.CHANNELS))
        self.assertEqual(len(d.BNCI_CHANNELS),22)
    def test_context_classifier_separate_from_motor(self):
        r=row(mean=-3);a=self.router.classify(r)
        r["power"]*=1e8;r["ok"][:]=False;r["y"][:]=2;r["phase"][:]=9
        for x,y in zip(a,self.router.classify(r),strict=True):np.testing.assert_array_equal(x,y)
        self.assertGreater(np.mean(a[0]=="eo"),.95)
    def test_future_mutation_no_effect(self):
        r=row(mean=-3);a=self.router.decisions(r);r["posterior"][70:]=1e3
        np.testing.assert_array_equal(a[:70],self.router.decisions(r)[:70])
    def test_two_previous_windows_and_gap(self):
        r=row(mean=-3);a=self.router.decisions(r)
        self.assertTrue((a[:8]==s.UNKNOWN).all())
        self.assertTrue(np.any(a[8:]=="eo"))
        r["tick"][60:]+=3
        self.assertTrue((self.router.decisions(r)[60:68]==s.UNKNOWN).all())
    def test_unknown_outlier_no_confidence_override(self):
        r=row(mean=1000)
        raw,accepted,confidence=self.router.classify(r)
        self.assertTrue((accepted==s.UNKNOWN).all())
        self.assertTrue((self.router.decisions(r)==s.UNKNOWN).all())
    def test_missing_posterior_and_missing_class_fail_closed(self):
        r=row();del r["posterior"];del r["p_ok"]
        self.assertTrue((self.router.decisions(r)==s.UNKNOWN).all())
        self.assertTrue((s.Router({"eo":[self.eo]}).decisions(self.eo)==s.UNKNOWN).all())
    def test_exact_pooled_fallback(self):
        r=row(mean=1000)
        a,c=s.routed_features(r,self.profile,self.router);b,_=t.features(r,self.profile,"pooled")
        np.testing.assert_allclose(a,b,equal_nan=True);self.assertTrue((c==s.UNKNOWN).all())
    def test_known_route_missing_baseline_falls_back(self):
        r=row(mean=-3);profile={"ec":self.profile["ec"]}
        a,c=s.routed_features(r,profile,self.router);b,_=t.features(r,profile,"pooled")
        np.testing.assert_allclose(a,b,equal_nan=True);self.assertTrue((c==s.UNKNOWN).all())
    def test_no_future_motor_feature(self):
        r=row(mean=-3);a,_=s.routed_features(r,self.profile,self.router);r["posterior"][70:]*=1e4;r["power"][70:]*=1e4
        b,_=s.routed_features(r,self.profile,self.router);np.testing.assert_allclose(a[:70],b[:70],equal_nan=True)
    def test_prefix_veto_cannot_restart_or_flip(self):
        r=row(16);base=np.array([0]+[1]*7+[0]+[2]*7)
        pooled=np.tile([.9,.1],(16,1));pooled[8:]=[.1,.9];routed=pooled.copy()
        c=np.array(["eo"]*16,dtype="U20");c[4]=s.UNKNOWN
        z=s.veto_only(r,base,pooled,routed,c)
        np.testing.assert_array_equal(z[:8],[0,1,1,1,0,0,0,0])
        self.assertTrue(np.all((z==0)|(z==base)))
        self.assertTrue(np.all(s.veto_only(r,base,pooled,routed,np.full(16,s.UNKNOWN))==0))
    def test_veto_gap_is_episode_boundary(self):
        r=row(12);r["tick"][6:]+=2;base=np.ones(12,int);p=np.tile([.9,.1],(12,1))
        # Neither the first frame nor first frame after missing time can be
        # independently corroborated by the two-consecutive-window rule.
        self.assertFalse(s.veto_only(r,base,p,p,np.full(12,"eo")).any())
    def test_bnci_native_complete_windows(self):
        trial=np.arange(48)*2000+1;labels=np.tile([1,2,3,4],12)
        starts,tick,y,group,phase=d.bnci_plan(97000,trial,labels,3)
        self.assertTrue((starts+250<=97000).all());self.assertTrue((np.diff(tick)==1).all())
        q=y>0;self.assertTrue((starts[q]>=2*250).all())
        self.assertTrue(set(y)=={-1,0,1,2,3,4})
        with self.assertRaises(ValueError):d.bnci_plan(97000,trial,np.ones(48,int),3)
    def test_bnci_rest_guard_and_no_mi_label(self):
        starts,tick,y,_,_=d.bnci_plan(25000,[],[],0)
        self.assertTrue((y==0).all() and starts[0]>=250 and starts[-1]+250<=24750)
        with self.assertRaises(ValueError):d.bnci_plan(25000,[1],[1],0)
    def test_post_alpha_features_and_invalid(self):
        fs=250;t0=np.arange(1000)/fs;x=np.stack([10*np.sin(2*np.pi*10*t0+i) for i in range(6)])
        a,q=d.post_features(x,fs,np.array([0,250,500,750]))
        self.assertTrue(q.all() and np.isfinite(a).all())
        x[:,250:500]=0
        _,q=d.post_features(x,fs,np.array([0,250,500,750]));self.assertFalse(q[1])

if __name__=="__main__":unittest.main()
