import unittest
import copy
import numpy as np
from neuroai.adaptive_evidence import (HISTORY,UNITS,METHODS,temporal_view,allocations,within,_max_windows,_max_trials,select_policies,audit_policies,decisions)
from neuroai.tiered_risk import CLASSES,LIMITS,TIERS,_hit,_stricter,_groups,measure_class
from neuroai.risk_fusion import pack_records

def record(group=0,dirty=False):
    y=np.repeat(np.arange(5),40) if group<3 else np.full(200,-1)
    n=len(y);a=np.where(y>0,.90,.03);winner=np.where(y>0,y,1)
    if dirty and group==0:a[:4]=.76
    q=np.full((n,4),.02);q[np.arange(n),winner-1]=.94
    return dict(a=a,q=q,strata=np.zeros(n,int),severity=np.zeros(n),active=np.where(a>.5,3,0),votes=np.full(n,3),margin=np.full(n,.92),
        ok=np.ones(n,bool),truth=y,trial=np.arange(n)//4 if group<3 else np.full(n,-1),group=group)
def records(dirty=False):return [record(g,dirty) for g in range(5)]
def policy(**kw):
    return dict(enabled=True,activity=.7,confidence=.5,slope=0.,votes=0,margin=0.,dwell=1,shift_enabled=False,fusion="quality",history=1,units=4)|kw

def family(h=1,units=4):
    return {str(c):[dict(_stricter(policy(history=h,units=units),i),tier=t,selection={}) for i,t in enumerate(TIERS)] for c in CLASSES}

class AdaptiveEvidenceTests(unittest.TestCase):
    def test_allocation_sums_and_bounds(self):
        for total in (8,16):
            a=allocations(total)
            self.assertTrue(a);self.assertIn((total//4,)*4,a)
            for v in a:self.assertEqual(sum(v),total);self.assertGreaterEqual(min(v),total//8)
        with self.assertRaises(ValueError):allocations(12)
    def test_allocated_budget(self):
        r={k:v/4 for k,v in LIMITS.items()}
        self.assertTrue(within(r,4));self.assertFalse(within(r,3));self.assertFalse(within(r,4,.8))
    def test_history_one_identity(self):
        p=pack_records(records())
        self.assertIs(temporal_view(p,1),p)
    def test_accumulation_uses_only_past(self):
        r=record();r["a"][40:44]=[.2,.8,.5,.9]
        p=pack_records([r]);q=temporal_view(p,3)
        self.assertEqual(q["a"][0],0);self.assertEqual(q["a"][1],0)
        self.assertAlmostEqual(q["a"][42],.5);self.assertAlmostEqual(q["a"][43],( .8+.5+.9)/3)
        p2=copy.deepcopy(p);p2["a"][43:]=.01;q2=temporal_view(p2,3)
        np.testing.assert_array_equal(q["a"][:43],q2["a"][:43])
    def test_quality_weighting(self):
        r=record();r["a"][40:42]=[.9,.1];r["severity"][40:42]=[0.,1.]
        q=temporal_view(pack_records([r]),2);self.assertAlmostEqual(q["a"][41],(.9+.1*.25)/1.25)
    def test_no_gap_or_boundary_bridge(self):
        r=record();r["ok"][45]=False
        for k in ("a","q","strata","severity","active","votes","margin"):r[k]=np.delete(r[k],45,axis=0)
        p=pack_records([r,record(1)]);v=temporal_view(p,3);a=np.zeros(len(p["ok"]));a[p["ok"]]=v["a"]
        self.assertEqual(a[46],0);self.assertEqual(a[47],0);self.assertGreater(a[48],0)
        self.assertEqual(a[201],0);self.assertEqual(a[202],0)
    def test_gross_and_stratum_transition_reset(self):
        r=record();r["strata"][45]=-1;r["strata"][50:]=1
        q=temporal_view(pack_records([r]),3)
        for i in (45,46,47,50,51):self.assertEqual(q["a"][i],0)
        self.assertGreater(q["a"][48],0);self.assertGreater(q["a"][52],0)
    def test_current_vote_not_reused_for_different_winner(self):
        r=record();r["q"][40:43]=[[.94,.02,.02,.02],[.94,.02,.02,.02],[.02,.94,.02,.02]]
        p=temporal_view(pack_records([r]),3)
        self.assertEqual(p["q"][42].argmax(),0);self.assertEqual(p["votes"][42],0)
    def test_trial_vectorized_matches_scalar(self):
        p=pack_records(records());g=_groups(p);h=np.stack([_hit(p,1,policy()),_hit(p,2,policy())])
        expected=[measure_class(x,p,g,1)["wrong_trial"] for x in h]
        actual=_max_trials(h,[v for c in CLASSES if c!=1 for v in g["cell_trials"][c]])
        np.testing.assert_allclose(actual,expected)
        np.testing.assert_allclose(_max_windows(h,g["idle"]),[measure_class(x,p,g,1)["idle"] for x in h])
    def test_select_and_audit_freeze_parameters(self):
        candidates={"quality":records()};p=select_policies(candidates);snapshot=copy.deepcopy(p)
        self.assertEqual(set(p),set(METHODS))
        for m,f in p.items():
            self.assertEqual(sum(f[str(c)][0]["units"] for c in CLASSES),8 if m.endswith("_half") else 16)
            for c,t in f.items():
                self.assertEqual(tuple(x["tier"] for x in t),TIERS)
                for x in t:self.assertTrue(within(x["selection"],x["units"],.8))
        a=audit_policies(p,{"quality":records(True)})
        self.assertEqual(p,snapshot)
        for m,f in a.items():
            for c,row in f.items():
                for old,new in zip(p[m][c],row["tiers"]):
                    self.assertEqual(old,{k:v for k,v in new.items() if k not in ("audit","audit_pass")})
    def test_audit_rejects_non_sum(self):
        p={"matched_v22":family()};p["matched_v22"]["1"][0]["units"]=5
        with self.assertRaises(ValueError):audit_policies(p,{"quality":records()})
    def test_missing_audit_veto(self):
        p={"matched_v22":{c:dict(tiers=t,selected=0) for c,t in family().items()}}
        d,_=decisions({"quality":record()},p)["matched_v22"]
        self.assertTrue((d==-1).all())
    def test_no_future_decision_change(self):
        a=audit_policies({"matched_v22":family(3)},{"quality":records()})
        r=record();z=copy.deepcopy(r);z["a"][80:]=.01
        x,_=decisions({"quality":r},a)["matched_v22"];y,_=decisions({"quality":z},a)["matched_v22"]
        np.testing.assert_array_equal(x[:80],y[:80])
    def test_fusion_chronology_mismatch(self):
        r=record();z=copy.deepcopy(r);z["strata"][0]=1
        with self.assertRaises(ValueError):decisions({"quality":r,"other":z},{})
    def test_invalid_history(self):
        with self.assertRaises(ValueError):temporal_view(pack_records(records()),4)

if __name__=="__main__":unittest.main()
