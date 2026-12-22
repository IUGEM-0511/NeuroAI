import copy
import unittest
import numpy as np
from neuroai.protected_evidence import (EXPERTS,FUSIONS,RECOVERY,METHODS,verifier_mask,packed_records,
    evidence_counts,zero_risk,_views,_mask,_negative,select_recovery,audit_recovery,decisions)
from neuroai.tiered_risk import CLASSES,TIERS,_stricter
from test_adaptive_evidence_v23 import record,policy

def records(dirty=False):
    return {k:[record(g,dirty) for g in range(5)] for k in EXPERTS+FUSIONS}

def one():
    return {k:record() for k in EXPERTS+FUSIONS}

def baseline(enabled=False,checked=False):
    f={str(c):[dict(_stricter(policy(enabled=enabled),i),tier=t,selection={}) for i,t in enumerate(TIERS)] for c in CLASSES}
    if not checked:return f
    return {m:{c:dict(tiers=[dict(t,audit_pass=enabled) for t in tiers],selected=0 if enabled else None) for c,tiers in f.items()} for m in ("matched_v22","temporal_only")}

def reclass(r,ix,c):
    r["a"][ix]=.99;r["q"][ix]=.01;r["q"][ix,c-1]=.97
    r["active"][ix]=3;r["votes"][ix]=3;r["margin"][ix]=.96

class ProtectedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sel=select_recovery(records(),baseline())
        cls.aud=audit_recovery(cls.sel,records())

    def test_chronology_mismatch(self):
        r=one();r["geometry"]["strata"][0]=1
        with self.assertRaises(ValueError):packed_records(r)

    def test_all_negative_classes_and_rest(self):
        r=records();p=packed_records(r,True)["equal"];neg=_negative(p,1)
        self.assertTrue(neg[p["truth"]==0].all());self.assertTrue(neg[p["truth"]==2].all())
        self.assertFalse(neg[p["truth"]==1].any());self.assertTrue(neg[p["group"]>=3].all())

    def test_verification_rejects_wrong_direction(self):
        p=packed_records(one())["geometry"]
        self.assertTrue(verifier_mask(p,1,0)[40]);self.assertFalse(verifier_mask(p,2,0)[40])

    def test_lag_uses_only_past(self):
        p=packed_records(one())["geometry"]
        v=verifier_mask(p,1,3)
        self.assertFalse(v[42]);self.assertTrue(v[43])
        q=copy.deepcopy(p);q["a"][50:]=0.
        np.testing.assert_array_equal(v[:53],verifier_mask(q,1,3)[:53])

    def test_gap_and_stratum_reset(self):
        p=packed_records(one())["geometry"];p["strata"][45]=-1;p["strata"][55:]=1
        v=verifier_mask(p,1,3)
        self.assertFalse(v[45:49].any());self.assertTrue(v[49])
        self.assertFalse(v[55:58].any());self.assertTrue(v[58])

    def test_gap_in_full_timeline(self):
        r=one()
        for p in r.values():
            p["ok"][45]=False
            for k in ("a","q","strata","severity","active","votes","margin"):p[k]=np.delete(p[k],45,axis=0)
        v=verifier_mask(packed_records(r)["geometry"],1,3)
        self.assertFalse(v[45:49].any());self.assertTrue(v[49])

    def test_spatial_evidence_nonoverlap(self):
        p=packed_records(one())
        for (key,ver,h),view,lag in _views(p,"separated"):
            self.assertIn(key,("geometry","fbcsp"));self.assertIn(ver,("geometry","fbcsp"))
            self.assertNotEqual(key,ver);self.assertEqual(lag-(h-1),3)

    def test_held_expert_never_in_proposer(self):
        for (key,ver,h),_,lag in _views(packed_records(one()),"held_expert"):
            self.assertNotIn(ver,key.split("+"));self.assertEqual(len(key.split("+")),2);self.assertEqual(lag,0)

    def test_selection_and_audit_zero_incremental_errors(self):
        for m in RECOVERY:
            for c in CLASSES:
                self.assertTrue(self.sel[m][str(c)])
                for t in self.sel[m][str(c)]:self.assertTrue(zero_risk(t["selection"]))
                row=self.aud[m][str(c)];self.assertIsNotNone(row["selected"])
                self.assertTrue(zero_risk(row["tiers"][row["selected"]]["audit"]))

    def test_selection_is_frozen(self):
        p=copy.deepcopy(self.sel);audit_recovery(p,records());self.assertEqual(p,self.sel)
        for m in RECOVERY:
            for c in CLASSES:
                for a,b in zip(p[m][str(c)],self.aud[m][str(c)]["tiers"]):
                    self.assertEqual(a,{k:v for k,v in b.items() if k not in ("audit","audit_pass")})

    def test_wrong_class_audit_veto(self):
        r=records()
        for rows in r.values():
            for p in rows:reclass(p,slice(80,120),1)
        a=audit_recovery(self.sel,r)
        for m in RECOVERY:
            self.assertIsNone(a[m]["1"]["selected"])
            self.assertTrue(any(t["audit"]["wrong_by_true"]["2"]>0 for t in a[m]["1"]["tiers"]))

    def test_rest_audit_veto(self):
        r=records()
        for rows in r.values():
            for p in rows[3:]:reclass(p,slice(0,200),1)
        a=audit_recovery(self.sel,r)
        for m in RECOVERY:self.assertIsNone(a[m]["1"]["selected"])

    def test_never_overwrites_baseline(self):
        d=decisions(one(),baseline(True,True),self.aud);b=d["matched_v22"][0]
        self.assertTrue((b>0).any())
        for m in RECOVERY:np.testing.assert_array_equal(d[m][0][b>0],b[b>0])

    def test_recovery_when_baseline_abstains(self):
        d=decisions(one(),baseline(False,True),self.aud)
        self.assertTrue((d["matched_v22"][0]==-1).all())
        for m in RECOVERY:self.assertTrue((d[m][0]>0).any())

    def test_baseline_conflict_cannot_be_rescued(self):
        r=one();reclass(r["fixed"],slice(45,60),2)
        b=baseline(True,True)
        for m in b:
            for t in b[m]["2"]["tiers"]:t["fusion"]="fixed"
        d=decisions(r,b,self.aud)
        for m in METHODS:
            self.assertTrue((d[m][0][45:60]==-1).all())
            self.assertGreaterEqual(d[m][1],15)

    def test_recovery_conflict_abstains(self):
        r=one();reclass(r["fixed"],slice(45,60),2)
        a=copy.deepcopy(self.aud)
        for c,proposal in (("1","quality"),("2","fixed")):
            row=a["risk_only"][c];i=row["selected"]
            row["tiers"][i].update(proposal=proposal,history=1,dwell=1,activity=.5,confidence=.4,margin=0.,votes=0,slope=0.)
        d=decisions(r,baseline(False,True),a)
        self.assertTrue((d["risk_only"][0][45:60]==-1).all())
        self.assertGreaterEqual(d["risk_only"][1],15)

    def test_missing_audit_fails_closed(self):
        r=copy.deepcopy(self.aud)
        for f in r.values():
            for row in f.values():
                for t in row["tiers"]:t["audit_pass"]=False
        d=decisions(one(),baseline(False,True),r)
        for m in RECOVERY:self.assertTrue((d[m][0]==-1).all())

    def test_no_future_changes(self):
        r=one();q=copy.deepcopy(r)
        for p in q.values():p["a"][70:]=0.
        x=decisions(r,baseline(False,True),self.aud)
        y=decisions(q,baseline(False,True),self.aud)
        for m in METHODS:np.testing.assert_array_equal(x[m][0][:70],y[m][0][:70])

    def test_silent_candidate_audit_off(self):
        r=records()
        for rows in r.values():
            for p in rows:p["a"][:]=.01
        a=audit_recovery(self.sel,r)
        for m in RECOVERY:
            for row in a[m].values():self.assertIsNone(row["selected"])

if __name__=="__main__":unittest.main()
