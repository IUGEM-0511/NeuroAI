import unittest
import numpy as np
from neuroai import rhythm_alignment as a, rhythm_alignment_data as d, rhythm_alignment_benchmark as b
from neuroai import module_transfer as old

class FakeRaw:
    def __init__(self,x,fs=250):
        self.x=x;self.ch_names=list(old.CHANNELS);self.info={"sfreq":fs};self.n_times=x.shape[1]
    def get_data(self,picks):return self.x[[self.ch_names.index(k) for k in picks]]

class RhythmAlignmentTests(unittest.TestCase):
    def rows(self,n=120):
        rng=np.random.default_rng(67);r={}
        y=np.repeat([0,1,2],n//3)
        for k in old.GROUPS:
            width=24*(1 if k=="direction" else len(old.GROUPS[k]))
            for m in d.MODES:
                z=rng.normal(size=(n,width*(3 if m=="hybrid" else 1)))
                z[:,0]+=(y==2)*2;z[:,1]+=(y>0)*2;r[m+"_"+k]=z
        r.update(y=y,kind=np.where(y>0,"hand","rest"),trial=np.repeat(np.arange(n//4),4),phase=np.tile(np.arange(4),n//4),
                 record=np.full(n,"mi-1-1"),domain=np.full(n,"mi"),person=np.ones(n,int),session=np.ones(n,int),start=np.arange(n,dtype=float))
        return r
    def test_reference_not_future(self):
        v=d.reference_ends([0,250,500,750,1000],[-2,-1,0,1,2],250)
        np.testing.assert_array_equal(v["rolling"],[0,250,500,750,1000])
        np.testing.assert_array_equal(v["event"],[0,250,500,500,500])
        self.assertTrue(np.all(v["event"]<=v["rolling"]))
    def test_explicit_anchor(self):
        v=d.reference_ends([1000,1250],[0,1],250,[625,625])
        np.testing.assert_array_equal(v["event"],[625,625])
    def test_signal_after_decision_cannot_change_features(self):
        rng=np.random.default_rng(3);x=rng.normal(0,10e-6,(len(old.CHANNELS),3000))
        def run(v):return d.extract(FakeRaw(v),[500,750],[1,1],["hand","hand"],[0,0],[0,1],1,1,"mi")
        a1=run(x);x[:,1000:]*=900;a2=run(x)
        for k in old.GROUPS:
            for m in d.MODES:np.testing.assert_allclose(a1[m+"_"+k],a2[m+"_"+k],equal_nan=True)
    def test_amplitude_shift_relative_power(self):
        rng=np.random.default_rng(7);x=rng.normal(0,8e-6,(len(old.CHANNELS),3000))
        def run(v):return d.extract(FakeRaw(v),[500,750],[1,1],["hand"]*2,[0,0],[0,1],1,1,"mi")
        x1=run(x);x2=run(x*2)
        self.assertFalse(np.allclose(x1["abs_motor"],x2["abs_motor"]))
        np.testing.assert_allclose(x1["event_motor"],x2["event_motor"],atol=1e-5)
    def test_missing_reference_abstain(self):
        rng=np.random.default_rng(7);x=rng.normal(0,8e-6,(len(old.CHANNELS),2000))
        r=d.extract(FakeRaw(x),[0,250,500],[0,1,1],["rest","hand","hand"],[0,1,1],[0,0,1],1,1,"mi")
        self.assertTrue(np.isfinite(r["abs_motor"]).all());self.assertTrue(np.isnan(r["rolling_motor"][:2]).all())
        self.assertTrue(np.isfinite(r["rolling_motor"][2]).all())
    def test_cognitive_negative_only_fit_independent_of_hand_labels(self):
        r=self.rows();h=a.Head("event","cognitive").fit(r);p,m=h.profile(r,5)
        s={k:v.copy() for k,v in r.items()};s["event_cognitive"][s["y"]>0]+=1000
        pp,mm=h.profile(s,5)
        for x,y in zip(p,pp):np.testing.assert_allclose(x,y)
        self.assertEqual(m["selected"],[5,0]);self.assertEqual(m["usable"],[5,0])
    def test_calibration_budgets(self):
        r=self.rows()
        h=a.Head("abs","direction").fit(r);_,au=h.profile(r,5);self.assertEqual(au["selected"],[3,2])
        h=a.Head("abs","motor").fit(r);_,au=h.profile(r,5);self.assertEqual(au["selected"],[5,5])
        s={k:v.copy() for k,v in r.items()};s["abs_motor"][s["y"]==0]=np.nan
        p,au=h.profile(s,5);self.assertIsNone(p);self.assertTrue(au["fallback"])
    def test_score_does_not_read_target_labels(self):
        r=self.rows();h=a.Head("hybrid","motor").fit(r);p,_=h.predict(r,r,5)
        s={k:v.copy() for k,v in r.items()};s["y"][:]=0
        q,_=h.predict(s,r,5);np.testing.assert_array_equal(p,q)
    def test_nested_group_selection_quality_independent(self):
        r=self.rows();q=a.selected_groups(r,0,5);v=a.selected_groups(r,0,10)
        self.assertEqual(q,v[:5]);r["abs_motor"][:]=np.nan;self.assertEqual(a.selected_groups(r,0,5),q)
    def test_independent_confirm(self):
        def row(x):return dict(auc=x,baseline_auc=.5,common=10,negative_common_delta={"rest":0})
        t={k:{"abs:0":row(.5),"event:5":row(.7)} for k in a.STAGES}
        c={k:{"abs:0":row(.5),"event:5":row(.505)} for k in a.STAGES}
        self.assertTrue(all(x["selected"]=="abs:0" for x in a.select_modules(t,c).values()))
        c=t.copy();self.assertTrue(all(x["selected"]=="event:5" for x in a.select_modules(t,c).values()))
    def test_stage_fallback(self):
        z={"abs:0:motor":np.array([.7,np.nan]),"abs:0:pair":np.array([.1,.6])}
        np.testing.assert_array_equal(a.stage(z,"abs",0,"motor"),[.7,.6])
    def test_candidate_no_missing_evidence(self):
        p=a.candidate({"motor":np.array([.9,.9]),"direction":np.array([.9,.9]),"cognitive":np.array([.9,np.nan])},.5,.5,.5)
        np.testing.assert_array_equal(p,[2,0])
    def test_risk_paired_new_error_and_gain(self):
        r=self.rows();base=np.zeros(120,int);p=base.copy();p[0]=1;p[40:44]=1
        v=a.compare(r,base,p);self.assertFalse(v["pass_risk"]);self.assertEqual(v["new_errors"],1)
        p[0]=0;self.assertTrue(a.compare(r,base,p)["pass_risk"])
    def test_dreyer_trial_three_complete(self):
        r=dict(y=np.array([1,1,1]),record=np.array(["dreyer-1-1"]*3),trial=np.array([0]*3),domain=np.array(["dreyer"]*3))
        self.assertEqual(a.trial_predictions(r,np.array([1,1,1]))[("dreyer-1-1",0)],(1,1))
        self.assertEqual(a.trial_predictions(r,np.array([1,1,0]))[("dreyer-1-1",0)],(1,0))
    def test_reject_shared_calibration_window(self):
        r=self.rows()
        with self.assertRaisesRegex(ValueError,"test window reused"):
            b.score(None,[(r,r)])
    def test_reject_future_calibration_session(self):
        r=self.rows();c={k:v.copy() for k,v in r.items()}
        c["record"][:]="mi-1-2";c["session"][:]=2
        with self.assertRaisesRegex(ValueError,"session not earlier"):
            b.score(None,[(r,c)])
    def test_source_partitions(self):
        self.assertFalse(set(b.HELD_EXTERNAL)&{p for t,p,s in b.FIT if t=="external"});self.assertFalse(set(b.EXT_CAL)&set(b.EXT_TEST))
        self.assertLess(max(b.EXT_CAL),min(b.EXT_TEST))

if __name__=="__main__":unittest.main()
