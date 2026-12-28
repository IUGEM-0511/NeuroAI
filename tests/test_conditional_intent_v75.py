import unittest
import numpy as np
from neuroai import conditional_intent as ci, conditional_intent_data as cd
from neuroai import independent_intent as ii, orthogonal_intent as oi, protected_intent as pi, physio_trajectory_data as td
from test_orthogonal_intent_v73 import example

def pool():
    records=[]
    for p in range(1,7):
        r=example(p,p)
        r["record"]=np.array([f"{p}-{v}" for v in r["record"]])
        r["task"]=np.where(r["y"]==1,"hand","idle" if p<=3 else "word")
        r["power"][r["y"]==0,3:,1]+=2 if p<=3 else -2
        records.append(r)
    return td.concat(records)

class ConditionalIntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=pool();cls.grid=ci.train_grid(cls.r);cls.p=cls.grid[1.].projector
        cls.b=oi.Detector("specific").fit(cls.r);cls.bands=ci.train_bands(cls.r)
    def test_context_support_and_weight(self):
        self.assertEqual(self.p.contexts,("idle","word"))
        _,weights,active=self.p.route(self.r)
        np.testing.assert_allclose(weights.sum(1),active.astype(float),atol=1e-10)
        self.assertGreater(active.sum(),0)
    def test_inference_no_task_label_or_metadata(self):
        r=example(8,8);raw=r.copy();raw["task"]=np.full(len(r["y"]),"different");raw["y"]=1-r["y"]
        raw["person"]=np.full(len(r["y"]),999);raw["record"]=np.full(len(r["y"]),"unseen")
        raw["phase"]=np.ones(len(r["y"]),int);raw["slot"]=np.full(len(r["y"]),99.)
        np.testing.assert_allclose(self.p.transform(r),self.p.transform(raw))
        np.testing.assert_allclose(self.grid[1.].score(r),self.grid[1.].score(raw))
    def test_negative_only_context_regression(self):
        r=pool();r["power"][r["y"]==1]+=500
        p=ci.ConditionalProjection().fit(r)
        np.testing.assert_allclose(self.p.coefs,p.coefs,atol=1e-10)
        np.testing.assert_allclose(self.p.means,p.means,atol=1e-10)
    def test_ood_conservative_fallback(self):
        r=example(8,8);r["power"][:,3:,1]+=1000
        _,w,a=self.p.route(r);self.assertFalse(a.any());self.assertEqual(w.sum(),0)
        np.testing.assert_allclose(self.p.raw(r),self.p.transform(r))
    def test_protected_axes_and_witnesses(self):
        for h in self.grid.values():
            audit=pi.invariant(self.r,h.projector)
            self.assertLess(audit["max_anchor_error"],1e-10)
            self.assertLess(max(audit["max_witness_error"].values()),1e-10)
    def test_context_permutation_keeps_tuple(self):
        r=pool();p=ci.permute_annotations(r,8)
        self.assertTrue(np.array_equal(r["power"],p["power"]))
        self.assertTrue(np.array_equal(p["y"],(p["task"]=="hand").astype(int)))
        self.assertFalse(np.array_equal(r["y"],p["y"]))
        for a in np.unique(r["record"]):
            m=r["record"]==a
            self.assertEqual(sorted(zip(r["task"][m],r["y"][m])),sorted(zip(p["task"][m],p["y"][m])))
    def test_calibration_no_late_trials(self):
        r=example(8,8);a,b=pi.trial_partition(r,r["y"])
        _,_,before=ci.choose(self.grid,self.b,r)
        e=ci.validate_bands(self.bands,r)
        r["power"][~(a|b)]+=1e5
        _,_,after=ci.choose(self.grid,self.b,r)
        self.assertEqual(before,after);self.assertEqual(e,ci.validate_bands(self.bands,r))
    def test_missing_calibration_safe_fallback(self):
        r=example(8,8);a,b=pi.trial_partition(r,r["y"]);r["power"][b]=np.nan
        h,selected,stats=ci.choose(self.grid,self.b,r)
        self.assertEqual(h.strength,0);self.assertIs(selected,self.b)
        self.assertEqual(stats["selected"],"specific")
        self.assertEqual(ci.validate_bands(self.bands,r)["selected"],{"mu":None,"beta":None})
    def test_band_feature_independence(self):
        r=example(8,8);h=self.bands["mu_absolute"];x=h.raw(r)
        r["power"][:,:,2:]+=500
        np.testing.assert_array_equal(x,h.raw(r))
        h=self.bands["mu_spatial"];x=h.raw(r)
        r["power"][:,:3,1]+=10
        np.testing.assert_allclose(x,h.raw(r),atol=1e-12)
    def test_fusion_no_evidence_unchanged(self):
        base=np.array([.1,.8,np.nan]);np.testing.assert_allclose(ci.combine(base,[]),base,equal_nan=True)
        np.testing.assert_allclose(ci.combine(base,[base]),base,equal_nan=True)
        self.assertTrue(np.isnan(ci.combine(base,[np.array([np.nan,.6,.8])])[0]))
    def test_audit_descriptive_no_mutation(self):
        before=self.p.dump();v=ci.shared_audit(self.r,self.p)
        self.assertEqual(before,self.p.dump());self.assertIn("idle",v["tasks"])
        self.assertEqual(v["known_negative_windows"],int((self.r["y"]==0).sum()))
    def test_missing_reference_fails_closed(self):
        r=example(8,8);r["reference"][0]=np.nan
        self.assertTrue(np.isnan(self.grid[1.].score(r)[0]))
        self.assertTrue(np.isfinite(self.bands["mu_absolute"].score(r)[0]))
    def test_valid_trials_only_complete_seconds(self):
        lat=2001+5000*np.arange(25);d=np.full(25,2000);d[3]=999;t=np.tile([1,2],13)[:25]
        st,q=cd.valid_trials(lat,d,t,130000,1000)
        self.assertEqual(st[0],2000);self.assertEqual(q.sum(),24);self.assertFalse(q[3])
        d[5]=6000
        with self.assertRaises(ValueError):cd.valid_trials(lat,d,t,130000,1000)
    def test_no_risk_promotion(self):
        np.testing.assert_array_equal(ii.authorize(np.array([1,2]),np.array([1.,1.]),.1,False),[0,0])

if __name__=="__main__":unittest.main()
