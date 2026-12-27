import unittest
import numpy as np
from neuroai import same_phase as sp, same_phase_data as sd, same_phase_benchmark as bench
from neuroai import rhythm_alignment as ra,module_transfer as mt

def rows(session=0,person=1):
    rng=np.random.default_rng(69+session);n=160
    y=np.repeat(np.tile([0,2],20),4);kind=np.where(y>0,"hand",np.repeat(np.tile(["word","word","subtraction","subtraction"],10),4))
    r=dict(y=y,kind=kind,record=np.full(n,f"scherer-{person}-{session}"),trial=np.repeat(np.arange(n//4),4),
           phase=np.tile(np.arange(4),n//4),person=np.full(n,person),domain=np.full(n,"scherer"),session=np.full(n,session),
           start=np.repeat(np.arange(n//4)*13+3,4)+np.tile(np.arange(4),n//4))
    r["ref_event_end"]=r["start"]-r["phase"]-3
    r["ref_rolling_end"]=r["start"].copy()
    for k,ch in mt.GROUPS.items():
        w=24*(1 if k=="direction" else len(ch));a=rng.normal(0,.25,(n,w))
        a[:,0]+=(y>0)*2;a[:,1]+=(y==2)*2
        r["abs_"+k]=a
        for mode in ("event","rolling"):
            r[mode+"_"+k]=a-rng.normal(0,.15,(n,w))
            r["refdiff_"+mode+"_"+k]=abs(rng.normal(.1,.04,(n,w)))
        r["hybrid_"+k]=np.c_[a,r["rolling_"+k],r["event_"+k]]
    return r

class SamePhaseTests(unittest.TestCase):
    def test_original_dictionary_only(self):
        names,canon=sd.semantic_classes(["WORD","SUB","NAV","HAND","FEET"])
        self.assertEqual(canon,["word","subtraction","navigation","hand","feet"])
        with self.assertRaises(ValueError):sd.semantic_classes(["baseline","count","letter","math","rotation"])
    def test_all_classes_same_native_clock(self):
        t=np.arange(5)*3300+512;y=np.arange(1,6)
        st,l,k,tr,p,a=sd.native_windows(t,y,20000,256,["word","subtraction","navigation","hand","feet"])
        self.assertEqual(l,[0]*12+[2]*4+[0]*4)
        for i in range(5):
            self.assertEqual(p[i*4:i*4+4],list(range(4)))
            np.testing.assert_array_equal(np.array(st[i*4:i*4+4])-t[i],np.arange(3,7)*256)
    def test_phase_shortcut_not_a_valid_metric(self):
        r=rows();r["phase"][r["y"]==0]=-1;r["kind"][r["y"]==0]="rest"
        a=(r["phase"]>=0).astype(float)
        self.assertEqual(ra.auc(r["y"]>0,a),1)
        self.assertIsNone(sp.matched_phase(r,a,a)["auc"])
    def test_phase_balanced_auc(self):
        r=rows();a=r["phase"].astype(float);z=(r["y"]>0).astype(float)
        q=sp.matched_phase(r,a,z);self.assertEqual(q["strata"],4)
        self.assertEqual(q["baseline"],.5);self.assertEqual(q["auc"],1)
    def test_common_support_missing_class_invalid(self):
        r=rows();x=np.where(r["y"]>0,1.,np.nan)
        self.assertFalse(sp.phase_coverage(r,np.isfinite(x))[0])
        self.assertIsNone(sp.matched_phase(r,x,x)["auc"])
    def test_coverage_gap_fails(self):
        r=rows();valid=np.ones(len(r["y"]),bool)
        valid[np.flatnonzero((r["phase"]==0)&(r["y"]==0))[:4]]=False
        self.assertFalse(sp.phase_coverage(r,valid)[0])
    def test_train_weights_balance_each_class_and_phase(self):
        r=rows();w=sp.fit_weights(r)
        for ph in range(4):
            self.assertAlmostEqual(w[(r["phase"]==ph)&(r["y"]==0)].sum(),1)
            self.assertAlmostEqual(w[(r["phase"]==ph)&(r["y"]>0)].sum(),1)
    def test_independent_baseline_checks(self):
        r=rows();profile=sp.fit_reference(r,"motor")
        r["refdiff_event_motor"][0]+=10
        r["event_motor"][1]-=10
        q,a=sp.reference_gate(r,"event","motor",profile)
        self.assertTrue(a["plausible"][0]);self.assertFalse(a["stationary"][0])
        self.assertFalse(a["plausible"][1]);self.assertTrue(a["stationary"][1])
        self.assertFalse(q[:2].any())
    def test_missing_reference_not_imputed(self):
        r=rows();p=sp.fit_reference(r,"motor");r["event_motor"][0]=np.nan
        q,_=sp.reference_gate(r,"event","motor",p)
        self.assertFalse(q[0])
    def test_chronological_whole_trials(self):
        r=rows();a,b=sp.prior_split(r)
        self.assertFalse(set(a["trial"])&set(b["trial"]))
        self.assertLess(a["start"].max()+3,b["start"].min())
    def test_personal_fit_two_classes_and_changes_boundary(self):
        r=rows();h=sp.Head("abs","motor").fit(r)
        p,a=h.profile(r)
        self.assertTrue(a["changed"]);self.assertEqual(a["selected"],[10,10])
        self.assertFalse(np.allclose(p[1],h.clf.coef_[0]))
    def test_hold_labels_do_not_enter_scoring(self):
        e,v,t=rows(0),rows(1),rows(2)
        # Source direction requires both target directions in its fit.
        fit=rows();fit["y"][np.flatnonzero(fit["y"]>0)[::2]]=1
        st=ra.Study().fit(fit);models=sp.fit(fit)
        a,m=sp.predict(st,models,e,v,t)
        t["y"][:]=0;t["kind"][:]="rest";t["phase"][:]=-1
        b,n=sp.predict(st,models,e,v,t)
        self.assertEqual(m["motor"]["choice"],n["motor"]["choice"])
        self.assertEqual(m["cognitive"]["choice"],n["cognitive"]["choice"])
        for k in a:np.testing.assert_allclose(a[k],b[k],equal_nan=True)
        with self.assertRaises(ValueError):sp.predict(st,models,e,v,v)
    def test_default_identical_and_missing_cog_abstains(self):
        a=np.full(8,.99);s=dict(motor_source=a,direction=a,cognitive_source=np.full(8,np.nan),motor_selected=a,cognitive_selected=np.full(8,np.nan))
        b,c=bench.command(s,None);np.testing.assert_array_equal(b,c);self.assertFalse(c.any())
        b,c=bench.command(s,(.5,.5,.5));self.assertFalse(c.any())
    def test_clamp_compares_same_physical_head(self):
        r={"kind":np.array(["word","hand"])}
        s={"cognitive_source":np.array([.1,.9]),"cognitive_same_head":np.array([.9,.9]),"cognitive_clamp":np.array([.8,.4])}
        c=bench.cognitive_counts(r,s)["cognitive_clamp"]
        self.assertEqual(c["word"]["added"],0);self.assertEqual(c["hand"]["lost"],1)
    def test_held_participants_not_training(self):
        self.assertFalse(set(bench.HELD_NATIVE)&(set(bench.TUNE_NATIVE)|set(bench.CHECK_NATIVE)|{bench.FIT_NATIVE[0]}))
        self.assertFalse(set(bench.HELD_EXTERNAL)&(set(bench.TUNE_EXTERNAL)|set(bench.CHECK_EXTERNAL)|{p for d,p,_ in bench.prev.FIT if d=="external"}))
        self.assertLess(max(bench.EXT_EARLY),min(bench.EXT_VALID));self.assertLess(max(bench.EXT_VALID),min(bench.EXT_TEST))

if __name__=="__main__":unittest.main()
