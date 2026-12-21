import unittest
import numpy as np
from neuroai.risk_fusion import (expert_evidence,risk_decisions,pack_records,risk_groups,measure,
    choose_risk_policy,audit_policy,IDLE_LIMIT,TIGHT_LIMIT,REST_LIMIT,SELECTION_MARGIN)

def policy(**kw):
    return dict(enabled=True,activity=.75,class_conf=.60,slope=0.,votes=2,margin=.10,dwell=1,
                shift_enabled=True,audit_pass=True,fusion="equal",idle_limit=IDLE_LIMIT,**{})|kw

def record(group,unsafe=False,shift=False):
    # Each task group has both reference idle and active samples. Rest is
    # unlabeled, no fabricated moment-by-moment ground truth.
    n=40
    y=np.r_[np.zeros(20,int),np.ones(20,int)] if group<3 else np.full(n,-1,int)
    a=np.where(y>0,.95,.05)
    if unsafe:a[:10]=.95
    return dict(a=a,q=np.tile([.85,.05,.05,.05],(n,1)),
                strata=np.full(n,1 if shift else 0),severity=np.zeros(n),
                active=np.where(a>.5,3,0),votes=np.full(n,3),margin=np.full(n,.80),
                ok=np.ones(n,bool),truth=y,trial=np.arange(n)//2 if group<3 else np.full(n,-1),group=group)

def records(unsafe_group=None,shift=False):
    return [record(g,g==unsafe_group,shift) for g in range(5)]

def decide(r,p):return risk_decisions(*(r[k] for k in ("a","q","strata","severity","active","votes","margin","ok")),p)

class RiskFusionTests(unittest.TestCase):
    def test_agreement_and_margin(self):
        a=np.array([[.9,.4,.8]])
        q=np.array([[[.7,.1,.1,.1],[.1,.7,.1,.1],[.6,.2,.1,.1]]])
        av,mv,m=expert_evidence(a,q,np.array([[.6,.2,.1,.1]]))
        self.assertEqual(av[0],2);self.assertEqual(mv[0],2);self.assertAlmostEqual(m[0],.4)
    def test_reject_bad_expert_probabilities(self):
        with self.assertRaises(ValueError):
            expert_evidence(np.ones((1,3)),np.ones((1,3,4)),np.array([[.7,.1,.1,.1]]))
    def test_veto_default(self):
        r=record(0);p=policy();p.pop("audit_pass")
        d=decide(r,p);self.assertFalse((d>0).any());self.assertTrue((d==0).any())
    def test_failed_audit_veto(self):
        self.assertFalse((decide(record(0),policy(audit_pass=False))>0).any())
    def test_disabled(self):
        self.assertTrue((decide(record(0),policy(enabled=False))==-1).all())
    def test_gross_shift_and_unsupported_shift(self):
        r=record(0);r["strata"][20:22]=[-1,1]
        d=decide(r,policy(shift_enabled=False));self.assertTrue((d[20:22]==-1).all());self.assertEqual(d[22],1)
    def test_consensus_and_margin(self):
        r=record(0);r["active"][20]=1;r["votes"][21]=1;r["margin"][22]=.02
        d=decide(r,policy());self.assertTrue((d[20:23]==-1).all());self.assertEqual(d[23],1)
    def test_causal_dwell_and_gap(self):
        r=record(0);r["ok"]=np.ones(41,bool);r["ok"][22]=False
        d=decide(r,policy(dwell=2));self.assertEqual(d[20],-1);self.assertEqual(d[21],1);self.assertEqual(d[22],-1);self.assertEqual(d[23],-1);self.assertEqual(d[24],1)
    def test_selection_maximizes_correct_within_budgets(self):
        p=choose_risk_policy({"equal":records(),"bad":records(0)})
        for limit,v in p.items():
            self.assertEqual(v["fusion"],"equal");self.assertTrue(v["enabled"])
            self.assertEqual(v["selection"]["correct_active"],[1.,1.,1.])
            self.assertLessEqual(v["selection"]["worst_idle"],limit*SELECTION_MARGIN)
            self.assertLessEqual(v["selection"]["worst_rest"],REST_LIMIT*SELECTION_MARGIN)
            self.assertFalse(v["audit_pass"])
    def test_audit_does_not_retune(self):
        p=choose_risk_policy({"equal":records()},limits=(IDLE_LIMIT,))[IDLE_LIMIT]
        passed=audit_policy(p,records());failed=audit_policy(p,records(0))
        self.assertTrue(passed["audit_pass"]);self.assertFalse(failed["audit_pass"])
        for k in p:
            if k!="audit_pass":self.assertEqual(p[k],failed[k])
    def test_rest_recording_not_pooled(self):
        rs=records();bad=record(3);bad["a"][0]=.95;bad["active"][0]=3
        rs.extend([record(3) for _ in range(10)]);rs.append(bad)
        p=audit_policy(policy(),rs)
        self.assertEqual(p["audit"]["worst_rest"],1/40);self.assertFalse(p["audit_pass"])
    def test_trial_any_false(self):
        rs=records();rs[0]["a"][0]=.95;rs[0]["active"][0]=3
        p=audit_policy(policy(),rs)
        self.assertEqual(p["audit"]["worst_idle"],1/20);self.assertEqual(p["audit"]["worst_idle_trial"],1/10)
    def test_shift_support_independently_rechecked(self):
        self.assertFalse(audit_policy(policy(shift_enabled=True),records())["audit_pass"])
        self.assertTrue(audit_policy(policy(shift_enabled=False),records())["audit_pass"])
    def test_record_boundaries(self):
        p=pack_records(records())
        self.assertEqual(len(p["ok"]),205);self.assertEqual(int((~p["ok"]).sum()),5)
        self.assertTrue((p["record"][~p["ok"]]==-1).all());self.assertEqual(len(set(p["trial"][p["trial"]>=0])),60)
    def test_missing_group_rejected(self):
        with self.assertRaises(ValueError):risk_groups(pack_records(records()[:-1]))
    def test_tight_budget(self):
        p=choose_risk_policy({"equal":records()},limits=(TIGHT_LIMIT,),conflict=False)[TIGHT_LIMIT]
        self.assertEqual(p["idle_limit"],TIGHT_LIMIT);self.assertEqual(p["votes"],0);self.assertEqual(p["margin"],0.)
    def test_invalid_chronology_and_threshold(self):
        r=record(0);r["ok"]=np.ones(39,bool)
        with self.assertRaises(ValueError):decide(r,policy())
        with self.assertRaises(ValueError):decide(record(0),policy(activity=.1))

if __name__=="__main__":unittest.main()
