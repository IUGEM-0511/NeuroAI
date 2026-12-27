import unittest
import numpy as np
from neuroai import baseline_reliability as b, rhythm_alignment as ra, rhythm_alignment_data as rd
from neuroai import baseline_reliability_benchmark as bench, module_transfer as old

def rows(session,person=1):
    rng=np.random.default_rng(680+session);n=120
    y=np.tile(np.repeat([0,1,2],2),20)
    r=dict(y=y,record=np.full(n,f"dreyer-{person}-{session}"),trial=np.repeat(np.arange(60),2),
        person=np.full(n,person),session=np.full(n,session),domain=np.full(n,"dreyer"),kind=np.where(y>0,"hand","fixation"),
        start=np.arange(n),phase=np.tile(np.arange(2),60))
    for k,channels in old.GROUPS.items():
        w=24*(1 if k=="direction" else len(channels));a=rng.normal(0,.3,(n,w))
        a[:,0]+=(y>0)*2;a[:,1]+=(y==2)*2
        r["abs_"+k]=a
        r["event_"+k]=a-rng.normal(0,.1,(n,w))
        r["rolling_"+k]=a-rng.normal(0,.1,(n,w))
        r["hybrid_"+k]=np.c_[a,r["rolling_"+k],r["event_"+k]]
    return r

class FakeRaw:
    def __init__(self,x):
        self.x=x;self.ch_names=list(old.CHANNELS);self.info={"sfreq":250};self.n_times=x.shape[1]
    def get_data(self,picks):return self.x[[self.ch_names.index(k) for k in picks]]

class BaselineReliabilityTests(unittest.TestCase):
    def test_reference_inverse(self):
        r=rows(1)
        ref=b.reference(r,"event","motor")
        # Changing decision window and relative feature equally leaves reference fixed.
        r["abs_motor"]+=42;r["event_motor"]+=42
        np.testing.assert_allclose(ref,b.reference(r,"event","motor"),atol=1e-12)
    def test_reference_outlier(self):
        r=rows(1);profile=b.fit_reference(r,"motor");self.assertIsNotNone(profile)
        r["event_motor"][0]+=100
        q=b.reliability(r,profile,"motor")
        self.assertFalse(q["event"][0]);self.assertFalse(q["hybrid"][0]);self.assertTrue(q["abs"][0])
    def test_missing_profile_fails_closed(self):
        r=rows(1);q=b.reliability(r,None,"motor")
        self.assertFalse(q["event"].any());self.assertFalse(q["rolling"].any());self.assertTrue(q["abs"].all())
    def test_stability_requires_sign_and_effect(self):
        np.testing.assert_array_equal(b.stability([-.3,.2],[-.2,-.2]),[True,False])
        np.testing.assert_array_equal(b.stability([.02,.3],[.1,np.nan]),[False,False])
    def test_group_not_window_auc(self):
        r=rows(1);a=(r["y"]>0).astype(float);v=b.paired_auc(r,a,a)
        self.assertEqual(v["groups"],[20,40]);self.assertEqual(v["gain"],0)
    def test_group_minimum(self):
        r=rows(1);a=np.full(len(r["y"]),np.nan);a[:12]=(r["y"][:12]>0)
        self.assertIsNone(b.paired_auc(r,a,a)["auc"])
    def test_future_or_same_record_rejected(self):
        e=rows(1);v=rows(2);b.chronological(e,v)
        for a,c in ((e,e),(v,e),(e,rows(2,2))):
            with self.assertRaises(ValueError):b.chronological(a,c)
    def test_test_labels_do_not_affect_selection(self):
        e,v,t=rows(1),rows(2),rows(3);st=ra.Study().fit(e)
        s,m=b.predict(st,e,v,t);t["y"][:]=0
        ss,mm=b.predict(st,e,v,t)
        self.assertEqual(m["choice"],mm["choice"])
        for k in s:np.testing.assert_allclose(s[k],ss[k],equal_nan=True)
    def test_cognitive_logit_shift_clamp(self):
        e,t=rows(1),rows(2);st=ra.Study().fit(e)
        source,p,c,a=b.cognitive(st,t,e)
        from scipy.special import logit
        np.testing.assert_allclose(logit(p)-logit(source),a["logit_shift"],atol=1e-10)
        self.assertTrue(np.all(c<=source));self.assertTrue(np.all(c<=p))
    def test_risk_fallback_identical(self):
        r=rows(3);x=np.full(len(r["y"]),.9)
        s=dict(motor_source=x,motor_selected=x,direction=x,cognitive_source=x)
        a,p=bench.command(r,s,None);np.testing.assert_array_equal(a,p)
    def test_missing_cognitive_never_commands(self):
        r=rows(3);x=np.full(len(r["y"]),.99)
        s=dict(motor_source=x,motor_selected=x,direction=x,cognitive_source=np.full_like(x,np.nan))
        a,p=bench.command(r,s,(.5,.5,.5));self.assertFalse(p.any());self.assertFalse(a.any())
    def test_true_reference_pair_diagnostic(self):
        rng=np.random.default_rng(68);x=rng.normal(0,10e-6,(len(old.CHANNELS),2500))
        r=rd.extract(FakeRaw(x),[0,500,750],[0,1,1],["rest","hand","hand"],[0,1,1],[-1,0,1],1,1,"mi",reference_diagnostics=True)
        self.assertTrue(np.isnan(r["refdiff_event_motor"][0]).all());self.assertTrue(np.isfinite(r["refdiff_event_motor"][1:]).all())
        self.assertTrue((r["refdiff_event_motor"][1:]>=0).all())
    def test_source_disjoint(self):
        history={(t,p) for t,p,*_ in bench.TUNE+bench.CHECK}
        fit={(t,p) for t,p,_ in bench.previous.FIT}
        held={(t,p) for plan in bench.HELD.values() for t,p,*_ in plan}
        self.assertFalse(held&(history|fit))
        for plan in bench.HELD.values():
            for _,_,e,v,t in plan:self.assertLess(max(e),min(v));self.assertLess(max(v),min(t))
if __name__=="__main__":unittest.main()
