import unittest
from copy import deepcopy
import numpy as np
from neuroai.tiered_risk import (CLASSES,LIMITS,TIERS,_groups,_hit,_within,_stricter,
    measure_class,select_tiers,audit_tiers,decisions,direction_metrics)
from neuroai.risk_fusion import pack_records

def policy(fusion="quality",**kw):
    return dict(enabled=True,activity=.7,confidence=.5,slope=0.,votes=0,margin=0.,dwell=1,shift_enabled=False,fusion=fusion,**{})|kw

def record(group,dirty=False,shift=False):
    # 40 windows per actual class per condition; each 4 windows a trial.
    y=np.repeat(np.arange(5),40) if group<3 else np.full(200,-1)
    n=len(y);a=np.where(y>0,.96,.04);winner=np.where(y>0,y,1)
    if dirty and group==0:a[:4]=.82;winner[:4]=1
    q=np.full((n,4),.02);q[np.arange(n),winner-1]=.94
    return dict(a=a,q=q,strata=np.full(n,1 if shift else 0),severity=np.zeros(n),active=np.where(a>.5,3,0),
        votes=np.full(n,3),margin=np.full(n,.92),ok=np.ones(n,bool),truth=y,trial=np.arange(n)//4 if group<3 else np.full(n,-1),group=group)
def records(dirty=False,shift=False):return [record(g,dirty,shift) for g in range(5)]
def fixture_tiers():
    return {str(c):[dict(_stricter(policy(),i),tier=t,selection={}) for i,t in enumerate(TIERS)] for c in CLASSES}

class TieredRiskTests(unittest.TestCase):
    def test_exact_direction_metrics(self):
        y=np.array([0,1,1,1,2,2,3,4]);d=np.array([1,1,2,-1,0,2,2,4])
        z=direction_metrics(y,d);self.assertEqual(z["wrong"],2);self.assertEqual(z["correct"],3);self.assertEqual(z["miss_or_idle"],2)
        self.assertEqual(z["by_class"]["1"]["wrong"],1);self.assertEqual(sum(map(sum,z["confusion"])),8)
        self.assertAlmostEqual(z["wrong_positive_all_fraction"],3/8)
    def test_kind_of_error(self):
        z=direction_metrics([1,1,2,2],[0,-1,1,2])
        self.assertEqual(z["wrong"],1);self.assertEqual(z["miss_or_idle"],2)
    def test_budget_partition(self):
        r={k:v/4 for k,v in LIMITS.items()}
        self.assertTrue(_within(r));self.assertFalse(_within(r,margin=.8))
        r["wrong"]+=.00001;self.assertFalse(_within(r))
    def test_wrong_true_class_group(self):
        rs=records();r=rs[0];r["q"][80:84]=[.94,.02,.02,.02]
        p=pack_records(rs);g=_groups(p);m=measure_class(_hit(p,1,policy()),p,g,1)
        self.assertAlmostEqual(m["wrong"],.1);self.assertAlmostEqual(m["wrong_trial"],.1)
        self.assertFalse(_within(m))
    def test_independent_audit_fallback_and_other_classes(self):
        rs=records();r=rs[0];r["a"][:4]=.72;r["active"][:4]=3
        original=fixture_tiers();snapshot=deepcopy(original)
        audited=audit_tiers(original,{"quality":rs})
        self.assertEqual(original,snapshot);self.assertFalse(audited["1"]["tiers"][0]["audit_pass"])
        self.assertEqual(audited["1"]["selected"],1)
        self.assertEqual(audited["2"]["selected"],0)
        d,_=decisions({"quality":r},audited)
        self.assertTrue((d[:40]==-1).all());self.assertGreater((d==1).sum(),0)
    def test_all_fail_class_off(self):
        rs=records();rs[0]["a"][:4]=.99;rs[0]["active"][:4]=3
        a=audit_tiers(fixture_tiers(),{"quality":rs})
        self.assertIsNone(a["1"]["selected"]);self.assertEqual(a["2"]["selected"],0)
        d,_=decisions({"quality":rs[0]},a);self.assertFalse((d==1).any());self.assertTrue((d==2).any())
    def test_missing_audit_is_veto(self):
        a={str(c):dict(tiers=fixture_tiers()[str(c)],selected=0) for c in CLASSES}
        d,_=decisions({"quality":record(0)},a);self.assertTrue((d==-1).all())
    def test_primary_only_never_uses_failed_tier(self):
        rs=records();rs[0]["a"][:4]=.72;rs[0]["active"][:4]=3
        a=audit_tiers(fixture_tiers(),{"quality":rs})
        d,_=decisions({"quality":rs[0]},a,primary_only=True);self.assertFalse((d==1).any())
    def test_nested_hits(self):
        p=pack_records(records(True));base=policy()
        x=[_hit(p,1,_stricter(base,i)) for i in range(3)]
        self.assertTrue(np.all(~x[2]|x[1]));self.assertTrue(np.all(~x[1]|x[0]))
    def test_gross_shift_and_invalid_reset(self):
        r=record(0);r["strata"][45]=-1;r["ok"][47]=False
        for k in ("a","q","strata","severity","active","votes","margin"):r[k]=np.delete(r[k],47,axis=0)
        p=pack_records([r]);h=_hit(p,1,policy(dwell=2))
        self.assertFalse(h[45]);self.assertFalse(h[46]);self.assertFalse(h[47]);self.assertFalse(h[48]);self.assertTrue(h[49])
    def test_conflicting_fusions_abstain(self):
        r=record(0);other=deepcopy(r);other["q"][40:80]=[.02,.94,.02,.02]
        a=audit_tiers(fixture_tiers(),{"quality":records()})
        a["2"]["tiers"][0]["fusion"]="other"
        d,n=decisions({"quality":r,"other":other},a)
        self.assertEqual(n,40);self.assertTrue((d[40:80]==-1).all())
    def test_fusion_chronology_validation(self):
        r=record(0);x=deepcopy(r);x["strata"][0]=1
        a=audit_tiers(fixture_tiers(),{"quality":records()})
        with self.assertRaises(ValueError):decisions({"quality":r,"other":x},a)
    def test_rest_recording_independently_checked(self):
        rs=records();r=record(3);r["a"][0]=.99;r["active"][0]=3;rs.append(r)
        a=audit_tiers(fixture_tiers(),{"quality":rs});self.assertFalse(a["1"]["tiers"][0]["audit_pass"])
        self.assertAlmostEqual(a["1"]["tiers"][0]["audit"]["rest"],1/200)
    def test_unsupported_class_group(self):
        rs=records();rs[0]["truth"][rs[0]["truth"]==4]=0
        with self.assertRaises(ValueError):_groups(pack_records(rs))
    def test_tier_selection_is_gate_only(self):
        p=select_tiers({"quality":records()})
        self.assertEqual(set(p),{"1","2","3","4"})
        for c,t in p.items():
            self.assertEqual(tuple(x["tier"] for x in t),TIERS)
            self.assertTrue(all(_within(x["selection"],margin=.8) for x in t))
            self.assertNotIn("audit_pass",t[0])
    def test_invalid_direction_labels(self):
        with self.assertRaises(ValueError):direction_metrics([1],[5])

if __name__=="__main__":unittest.main()
