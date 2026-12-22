import copy
import unittest
import numpy as np
from neuroai.trust_gain import (_features,fit_detector,trust_scores,RiskContext,select_policies,audit_policies,
    decisions,VARIANTS,_candidate_mask,reference)
from neuroai.protected_evidence import packed_records,EXPERTS,FUSIONS
from test_adaptive_evidence_v23 import record

def records():
    return {k:[record(g) for g in range(5)] for k in EXPERTS+FUSIONS}

def raw(r):
    a=np.repeat(r["a"][:,None],3,axis=1);q=np.repeat(r["q"][:,None,:],3,axis=1)
    return dict(a=a,p=q.copy(),l=q.copy())

def fixture():
    p=packed_records(records(),True)["equal"];n=len(p["ok"]);y=p["truth"]
    b=np.full(n,-1,int);occupied=np.zeros(n,bool)
    # sparse reference correct outputs and one predictable direction error
    for c in range(1,5):
        ix=np.flatnonzero(p["ok"]&(y==c));b[ix[::7]]=c
    ix=np.flatnonzero(p["ok"]&(p["group"]==0)&(y==2));b[ix[1]]=1
    occupied=b>0
    sc=np.full((n,4),.02);sup=np.zeros((n,4),int)
    for c in range(1,5):
        m=y==c;sc[m,c-1]=.97;sup[m,c-1]=3
    sc[~p["ok"]]=0
    return p,b,occupied,sc,sup

class TrustGainTests(unittest.TestCase):
    def test_features_shape(self):
        r=record();x,s=_features(raw(r),r)
        self.assertEqual(x.shape[:2],(len(r["ok"]),4));self.assertEqual(s.shape,(len(r["ok"]),4))
        self.assertEqual(s[40,0],3);self.assertEqual(s[40,1],0)

    def test_no_future_features(self):
        r=record();w=raw(r);z=copy.deepcopy(w);z["a"][65:]=.01
        a,_=_features(w,r);b,_=_features(z,r)
        np.testing.assert_array_equal(a[:65],b[:65])

    def test_gross_and_quality_reset(self):
        r=record();r["strata"][43]=-1;r["strata"][50:]=1
        x,_=_features(raw(r),r)
        for i in (43,44,50):self.assertTrue((x[i,:,-1]==0).all())
        self.assertTrue((x[46,:,-1]==1).all())

    def test_missing_window_resets_history(self):
        r=record();r["ok"][44]=False
        for k in ("a","q","strata","severity","active","votes","margin"):r[k]=np.delete(r[k],44,axis=0)
        x,_=_features(raw(r),r)
        self.assertEqual(x[44,0,-1],0);self.assertEqual(x[46,0,-1],1)

    def test_bad_scores_rejected(self):
        r=record();w=raw(r);w["p"][0,0,0]=2.
        with self.assertRaises(ValueError):_features(w,r)

    def test_detector_separates_correct_candidate(self):
        rows=[record(k) for k in range(5)];m=fit_detector([(raw(r),r) for r in rows])
        s,sup=trust_scores(m,raw(rows[0]),rows[0]);self.assertEqual(s.shape,(200,4))
        for c in range(1,5):
            self.assertGreater(s[rows[0]["truth"]==c,c-1].mean(),s[rows[0]["truth"]!=c,c-1].mean())
            self.assertGreater(m["counts"][c-1],0)

    def test_detector_gross_not_scored(self):
        r=record();model=fit_detector([(raw(record(k)),record(k)) for k in range(5)])
        r["strata"][42]=-1;s,v=trust_scores(model,raw(r),r)
        self.assertTrue((s[42]==0).all());self.assertTrue((v[42]==0).all())

    def test_no_cross_pair_risk_transfer(self):
        p,b,_,s,v=fixture();ctx=RiskContext(p,b,1);mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0]
        other=np.flatnonzero((p["truth"]==3)&(p["group"]==0))[0]
        mask[wrong]=False;mask[other]=True
        self.assertIsNone(ctx.check(mask))

    def test_no_new_wrong_trial_even_same_pair(self):
        p,b,_,s,v=fixture();ctx=RiskContext(p,b,1);mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0];trial=p["trial"][wrong]
        other=np.flatnonzero((p["truth"]==2)&(p["group"]==0)&(p["trial"]!=trial))[0]
        mask[wrong]=False;mask[other]=True
        self.assertIsNone(ctx.check(mask))

    def test_mixed_idle_active_trial_identity_is_pair_specific(self):
        p,b,_,_,_=fixture()
        wrong=np.flatnonzero((b==1)&(p["truth"]==2))[0]
        trial=p["trial"][wrong]
        # Two different true states share a trial, as in actual cued data.
        idle=np.flatnonzero((p["truth"]==0)&(p["group"]==0))[0]
        p["trial"][idle]=trial
        # A separate idle-error trial provides an apparent count budget.
        other_idle=np.flatnonzero((p["truth"]==0)&(p["group"]==0)&(p["trial"]!=trial))[0]
        b[other_idle]=1
        ctx=RiskContext(p,b,1);mask=b==1;mask[other_idle]=False;mask[idle]=True
        good=np.flatnonzero((p["truth"]==1)&~mask)[0];mask[good]=True
        self.assertIsNone(ctx.check(mask))

    def test_no_cross_condition_transfer(self):
        p,b,_,s,v=fixture();ctx=RiskContext(p,b,1);mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0]
        other=np.flatnonzero((p["truth"]==2)&(p["group"]==1))[0]
        mask[wrong]=False;mask[other]=True
        self.assertIsNone(ctx.check(mask))

    def test_unchanged_risk_with_correct_gain(self):
        p,b,_,_,_=fixture();ctx=RiskContext(p,b,1);mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0];mask[wrong]=False
        ix=np.flatnonzero((p["truth"]==1)&~mask)[0];mask[ix]=True
        r=ctx.check(mask);self.assertEqual(sum(r["correct_gain"]),1);self.assertEqual(r["error_reduction"],1)

    def test_allowed_same_pair_same_trial_with_gain(self):
        p,b,_,_,_=fixture();ctx=RiskContext(p,b,1);mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0];trial=p["trial"][wrong]
        other=np.flatnonzero((p["truth"]==2)&(p["trial"]==trial)&~mask)[0]
        mask[wrong]=False;mask[other]=True
        ix=np.flatnonzero((p["truth"]==1)&~mask)[0];mask[ix]=True
        r=ctx.check(mask);self.assertIsNotNone(r);self.assertEqual(r["error_reduction"],0)

    def test_no_quality_stratum_transfer(self):
        p,b,_,_,_=fixture();mask=b==1
        wrong=np.flatnonzero(mask&(p["truth"]==2))[0];trial=p["trial"][wrong]
        other=np.flatnonzero((p["truth"]==2)&(p["trial"]==trial)&~mask)[0]
        p["strata"][np.searchsorted(np.flatnonzero(p["ok"]),other)]=1
        ctx=RiskContext(p,b,1);mask[wrong]=False;mask[other]=True
        ix=np.flatnonzero((p["truth"]==1)&~mask)[0];mask[ix]=True
        self.assertIsNone(ctx.check(mask))

    def test_no_cross_rest_record_transfer(self):
        p,b,_,_,_=fixture();a=np.flatnonzero(p["group"]==3)[0];z=np.flatnonzero(p["group"]==4)[0];b[a]=1
        ctx=RiskContext(p,b,1);mask=b==1;mask[a]=False;mask[z]=True
        self.assertIsNone(ctx.check(mask))

    def test_no_correct_loss_per_condition(self):
        p,b,_,_,_=fixture();ctx=RiskContext(p,b,1);mask=b==1
        ix=np.flatnonzero((p["truth"]==1)&mask&(p["group"]==0))[0];mask[ix]=False
        other=np.flatnonzero((p["truth"]==1)&~mask&(p["group"]==1))[:5];mask[other]=True
        self.assertIsNone(ctx.check(mask))

    def test_no_rest_transfer(self):
        p,b,_,_,_=fixture();ctx=RiskContext(p,b,1);mask=b==1;mask[np.flatnonzero(p["group"]==3)[0]]=True
        self.assertIsNone(ctx.check(mask))

    def test_meta_net_veto_and_add(self):
        p,b,occ,s,v=fixture();sel=select_policies(p,b,occ,s,v)
        aud=audit_policies(p,b,occ,s,v,sel);d=decisions(p,b,occ,s,v,aud)
        prior_wrong=(b>0)&(p["truth"]>0)&(b!=p["truth"])
        self.assertTrue((d["meta_net"]==p["truth"])[(p["truth"]>0)&~prior_wrong].all())
        self.assertTrue((d["meta_net"][prior_wrong]==-1).all())
        self.assertEqual(int(((d["meta_net"]>0)&(d["meta_net"]!=p["truth"])).sum()),0)
        self.assertTrue(np.count_nonzero(d["meta_veto"]>0)<np.count_nonzero(b>0))
        self.assertTrue(np.count_nonzero(d["meta_additive"]>0)>np.count_nonzero(b>0))

    def test_no_relabel_or_conflict_resolution(self):
        p,b,occ,s,v=fixture();ix=np.flatnonzero((p["truth"]==1)&(b==-1))[0];occ[ix]=True
        sel=select_policies(p,b,occ,s,v);aud=audit_policies(p,b,occ,s,v,sel)
        for d in decisions(p,b,occ,s,v,aud).values():
            self.assertEqual(d[ix],-1);self.assertFalse(((b>0)&(d>0)&(d!=b)).any())

    def test_audit_does_not_mutate(self):
        p,b,occ,s,v=fixture();sel=select_policies(p,b,occ,s,v);snap=copy.deepcopy(sel)
        audit_policies(p,b,occ,s,v,sel);self.assertEqual(snap,sel)

    def test_audit_no_support_fallback(self):
        p,b,occ,s,v=fixture();sel=select_policies(p,b,occ,s,v);s2=np.zeros_like(s);v2=np.zeros_like(v)
        aud=audit_policies(p,b,occ,s2,v2,sel)
        for d in decisions(p,b,occ,s2,v2,aud).values():np.testing.assert_array_equal(b,d)

    def test_failed_audit_cannot_emit(self):
        p,b,occ,s,v=fixture();sel=select_policies(p,b,occ,s,v);aud=audit_policies(p,b,occ,s,v,sel)
        for f in aud.values():
            for row in f.values():
                for t in row["tiers"]:t["audit_pass"]=False
        for d in decisions(p,b,occ,s,v,aud).values():np.testing.assert_array_equal(b,d)

    def test_shape_validation(self):
        p,b,occ,s,v=fixture()
        with self.assertRaises(ValueError):select_policies(p,b,occ,s[:-1],v)

if __name__=="__main__":unittest.main()
