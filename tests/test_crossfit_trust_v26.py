import copy
import unittest
import numpy as np
from neuroai.crossfit_trust import (GROUPS,EXTRA_REST,VARIANTS,donor_pairs,group_of,training_rows,join_rows,
    fit_crossfit,trust_views,select_policies,audit_policies,decisions,stable_check,thresholds,coverage_curve)
from neuroai.trust_gain import RiskContext
from neuroai.noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST
from test_trust_gain_v25 import fixture,raw
from test_adaptive_evidence_v23 import record

def view_fixture():
    p,b,occ,sc,su=fixture()
    allow=np.ones_like(sc,bool)
    return p,b,occ,{m:(sc.copy(),su.copy(),allow.copy()) for m in VARIANTS}

class CrossfitTrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows=training_rows([(raw(record(k)),record(k)) for k in range(3)])
        rest=training_rows([(raw(record(k)),record(k)) for k in (3,4)])
        cls.detector=fit_crossfit(rows,rows,rows,rest)

    def test_exclusion_both_encoder_and_donor(self):
        for s in range(1,10):
            pairs=donor_pairs(s)
            self.assertEqual(len(pairs),2)
            self.assertEqual(pairs[0],pairs[1][::-1])
            union=set()
            for a,b in pairs:
                self.assertNotEqual(a,b);self.assertNotIn(group_of(s),(a,b));self.assertNotIn(s,GROUPS[a]);self.assertNotIn(s,GROUPS[b]);union.update(GROUPS[b])
            self.assertEqual(len(union),6)

    def test_new_rest_disjoint(self):
        self.assertEqual(len(EXTRA_REST),10)
        self.assertTrue(set(EXTRA_REST).isdisjoint(TRAIN_REST+VALID_REST+TEST_REST))

    def test_training_stride_and_rest_negative(self):
        r=record(0);x,y,sp=training_rows([(raw(r),r)])
        self.assertEqual(x.shape[:2],(len(y),4));self.assertEqual(len(y),len(np.arange(0,len(r["ok"]),3)))
        r=record(3);x,y,sp=training_rows([(raw(r),r)])
        self.assertTrue((y==0).all())

    def test_join_rows(self):
        r=record(0);a=training_rows([(raw(r),r)]);b=join_rows([a,a])
        self.assertEqual(len(b[1]),2*len(a[1]))

    def test_models_fit_with_added_rest(self):
        counts=self.detector["block_counts"];self.assertTrue(all(n>0 for n in counts))
        self.assertIsNotNone(self.detector["right"]);self.assertTrue(all(m is not None for m in self.detector["models"]))
        self.assertEqual(len(self.detector["peers"]),2)

    def test_trust_views_detect_correct_class(self):
        r=record(0);v=trust_views(self.detector,raw(r),r)
        self.assertEqual(set(v),set(VARIANTS))
        for method,(s,sp,allow) in v.items():
            for c in range(1,5):
                self.assertGreater(s[r["truth"]==c,c-1].mean(),s[r["truth"]!=c,c-1].mean())
            self.assertEqual(allow.dtype,bool)

    def test_right_specialist_can_only_lower_right_score(self):
        r=record();v=trust_views(self.detector,raw(r),r)
        self.assertTrue((v["right_guard"][0][:,1]<=v["crossfit"][0][:,1]).all())
        np.testing.assert_array_equal(v["right_guard"][0][:,[0,2,3]],v["crossfit"][0][:,[0,2,3]])

    def test_right_requires_two_experts(self):
        r=record();w=raw(r);w["a"][:,:2]=0
        v=trust_views(self.detector,w,r)
        self.assertFalse(v["right_guard"][2][:,1].any())
        self.assertFalse(v["stable"][2].any())

    def test_guard_no_gross_or_stratum_bridge(self):
        r=record();r["strata"][85]=-1;r["strata"][90:]=1
        v=trust_views(self.detector,raw(r),r)
        for i in (85,86,90):self.assertFalse(v["right_guard"][2][i,1]);self.assertFalse(v["stable"][2][i].any())

    def test_future_not_used(self):
        r=record();w=raw(r);z=copy.deepcopy(w);z["a"][100:]=0
        v=trust_views(self.detector,w,r);u=trust_views(self.detector,z,r)
        for m in VARIANTS:
            for a,b in zip(v[m],u[m]):np.testing.assert_array_equal(a[:100],b[:100])

    def test_gate_quantiles_are_unique_descending(self):
        v=np.array([.13,.55,.72,.79]);t=thresholds(v,np.ones(len(v),bool))
        self.assertEqual(list(t),sorted(set(t),reverse=True));self.assertTrue(any(x not in (.05,.10,.20,.30,.40,.50,.60,.70,.80,.90,.95,.98,.995) for x in t))

    def test_stability_rejects_one_trial_one_condition(self):
        p,b,occ,_=view_fixture();ctx=RiskContext(p,b,2);hit=b==2
        i=np.flatnonzero((p["truth"]==2)&~hit&(p["group"]==0))[0];hit[i]=True
        self.assertIsNotNone(stable_check(ctx,hit,p,"crossfit",2))
        self.assertIsNone(stable_check(ctx,hit,p,"right_guard",2));self.assertIsNone(stable_check(ctx,hit,p,"stable",2))

    def test_stability_rejects_augmented_single_trial(self):
        p,b,_,_=view_fixture();ctx=RiskContext(p,b,2);hit=b==2
        for k in range(3):
            i=np.flatnonzero((p["truth"]==2)&~hit&(p["group"]==k))[0];hit[i]=True
        self.assertIsNone(stable_check(ctx,hit,p,"stable",2))

    def test_stability_accepts_two_trials_two_conditions(self):
        p,b,_,_=view_fixture();ctx=RiskContext(p,b,2);hit=b==2
        ix=np.flatnonzero((p["truth"]==2)&~hit&(p["group"]==0));hit[ix[0]]=True
        hit[ix[np.flatnonzero(p["trial"][ix]!=p["trial"][ix[0]])[0]]]=True
        hit[np.flatnonzero((p["truth"]==2)&~hit&(p["group"]==1))[0]]=True
        r=stable_check(ctx,hit,p,"stable",2);self.assertIsNotNone(r);self.assertEqual(r["new_correct_trials_by_condition"],[2,1,0])

    def test_right_guard_blocks_added_wrong_trial(self):
        p,b,_,_=view_fixture();ctx=RiskContext(p,b,2);hit=b==2
        hit[np.flatnonzero((p["truth"]==3)&(p["group"]==0)&~hit)[0]]=True
        self.assertIsNone(stable_check(ctx,hit,p,"right_guard",2))

    def test_gate_audit_frozen_and_no_relabel(self):
        p,b,occ,v=view_fixture();ix=np.flatnonzero((p["truth"]==1)&(b==-1))[0];occ[ix]=True
        frozen=select_policies(p,b,occ,v);snap=copy.deepcopy(frozen)
        checked=audit_policies(p,b,occ,v,frozen);self.assertEqual(frozen,snap)
        for d in decisions(p,b,occ,v,checked).values():
            self.assertEqual(d[ix],-1);self.assertFalse(((b>0)&(d>0)&(b!=d)).any())
            self.assertGreater((d==p["truth"])[p["truth"]>0].sum(),(b==p["truth"])[p["truth"]>0].sum())

    def test_audit_fallback_on_no_evidence(self):
        p,b,occ,v=view_fixture();frozen=select_policies(p,b,occ,v)
        empty={m:(np.zeros_like(s),np.zeros_like(u),np.zeros_like(a)) for m,(s,u,a) in v.items()}
        checked=audit_policies(p,b,occ,empty,frozen)
        for d in decisions(p,b,occ,empty,checked).values():np.testing.assert_array_equal(d,b)

    def test_no_audit_approval_no_change(self):
        p,b,occ,v=view_fixture();frozen=select_policies(p,b,occ,v);checked=audit_policies(p,b,occ,v,frozen)
        for f in checked.values():
            for r in f.values():
                for t in r["tiers"]:t["audit_pass"]=False
        for d in decisions(p,b,occ,v,checked).values():np.testing.assert_array_equal(d,b)

    def test_coverage_curve_support_and_risk(self):
        s=np.array([.5,.6,.7,.8,.9,.95]);y=np.array([True,True,True,False,True,True]);f=np.zeros(6,int)
        c=coverage_curve(s,y,f,(.5,.9,1.))
        self.assertEqual(c[0]["n"],6);self.assertAlmostEqual(c[0]["risk"],1/6);self.assertEqual(c[0]["supported_folds"],1)
        self.assertEqual(c[1]["wrong"],0);self.assertEqual(c[1]["supported_folds"],0);self.assertIsNone(c[2]["risk"])

    def test_coverage_empty(self):
        a=coverage_curve(np.array([]),np.array([],bool),np.array([],int))
        self.assertTrue(all(r["coverage"] is None and r["risk"] is None for r in a))

if __name__=="__main__":unittest.main()
