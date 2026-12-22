"""Split stage calibration, no added-risk recovery, and new data invariants."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from neuroai import split_risk as s
from neuroai import personal_calibration as pc
from neuroai import spatial_conflict as sc
from neuroai import weibo_split_data as w
from neuroai.split_risk_benchmark import scope,error_audit

def fixture():
    y=np.repeat([0,1,2],5)
    a=np.column_stack([np.where(y==0,.2,.9),np.where(y==1,.1,np.where(y==2,.9,.5))])
    base=np.full(len(y),-1)
    profile=dict(thresholds=pc.ANCHOR,cal=dict(s=a.copy(),y=y.copy(),base=base.copy(),ok=np.ones(len(y),bool)))
    return dict(y=y,person=1,ok=np.ones(len(y),bool),scores=a.copy(),raw=a.copy(),base=base.copy(),profile=profile)

class CalibrationTests(unittest.TestCase):
    def test_stage_calibration_positive_slope(self):
        r=fixture();p=np.stack([s.fit_calibration([(r["scores"],r["y"],1.)],k) for k in (0,1)])
        self.assertTrue((p[:,0]>0).all())
        v=s.calibrate(r["scores"],p);self.assertTrue(np.isfinite(v).all());self.assertTrue(((v>0)&(v<1)).all())
    def test_direction_calibration_ignores_idle(self):
        r=fixture();a=s.fit_calibration([(r["scores"],r["y"],1.)],1)
        r["scores"][r["y"]==0,1]=.001
        np.testing.assert_allclose(a,s.fit_calibration([(r["scores"],r["y"],1.)],1))
    def test_motion_calibration_ignores_hand_score(self):
        r=fixture();a=s.fit_calibration([(r["scores"],r["y"],1.)],0)
        r["scores"][:,1]=.99
        np.testing.assert_allclose(a,s.fit_calibration([(r["scores"],r["y"],1.)],0))
    def test_direction_inversion_disabled(self):
        r=fixture();r["scores"][:,1]=1-r["scores"][:,1]
        self.assertIsNone(s.fit_calibration([(r["scores"],r["y"],1.)],1))
    def test_invalid_calibration(self):
        with self.assertRaises(ValueError):s.calibrate(np.ones((1,2))*2,np.ones((2,2)))
    def test_bottleneck_and_product(self):
        a=np.array([.8,.9]);b=np.array([.6,.7])
        np.testing.assert_allclose(s.evidence(a,b,"bottleneck"),b);np.testing.assert_allclose(s.evidence(a,b,"product"),a*b)
    def test_stage_blocks_ignores_unusable_donor(self):
        from unittest.mock import patch
        r=fixture();good=(np.zeros((15,2)),r["y"]);bad=(np.zeros((2,2)),np.zeros(2,int))
        with patch("neuroai.split_risk.th.block",side_effect=lambda x,a,b:x):
            z=s.stage_blocks([good,bad,good],good,60,80)
        self.assertEqual([v[2] for v in z],[.25,.25,.5])

class GateTests(unittest.TestCase):
    def test_accepted_never_flipped(self):
        r=fixture();r["base"][10:]=1
        self.assertTrue((s.recover(r,[s.FIXED]*2)[10:]==1).all())
    def test_quality_failure_rejected(self):
        r=fixture();r["ok"][10:]=False
        self.assertTrue((s.recover(r,[s.FIXED]*2)[10:]==-1).all())
    def test_runtime_labels_unused(self):
        r=fixture();a=s.recover(r,[s.FIXED]*2);r["y"]=np.zeros(15,int)
        np.testing.assert_array_equal(a,s.recover(r,[s.FIXED]*2))
    def test_motion_gate_learns_idle_floor(self):
        r=fixture();r["profile"]["cal"]["s"][0]=[.74,.10]
        g=s.gates(r["profile"],1,s.FIXED);self.assertGreater(g["motion"],.74)
        h=s.gates(r["profile"],2,s.FIXED);self.assertAlmostEqual(h["motion"],pc.ANCHOR[0])
    def test_direction_gate_learns_opposite_floor(self):
        r=fixture();r["profile"]["cal"]["s"][10]=[.9,.24]
        g=s.gates(r["profile"],1,s.FIXED);self.assertGreater(g["hand"],.76)
    def test_no_correct_calibration_recovery_disables(self):
        r=fixture();r["profile"]["cal"]["base"][5:10]=1
        self.assertIsNone(s.gates(r["profile"],1,s.FIXED))
    def test_class_specific_selection(self):
        r=fixture()
        z=s.select([r]);self.assertTrue(sc.strict(z["development"]));self.assertTrue(all(p is not None for p in z["params"]))
    def test_one_class_may_disable(self):
        r=fixture();r["profile"]["cal"]["base"][5:10]=1
        z=s.select([r]);self.assertIsNone(z["params"][0]);self.assertIsNotNone(z["params"][1])
    def test_no_profile_fallback(self):
        r=fixture();r["profile"]=None
        np.testing.assert_array_equal(s.recover(r,[s.FIXED]*2),r["base"])
    def test_disabled_params_fallback(self):
        r=fixture();np.testing.assert_array_equal(s.recover(r,[None,None]),r["base"])
    def test_no_overlap_between_hand_gates(self):
        r=fixture();r["scores"][:]=[.95,.5]
        self.assertTrue((s.recover(r,[s.FIXED]*2)==-1).all())
    def test_ood_never_recoded_rest(self):
        r=fixture();r["y"][0]=3
        rr=scope(r);self.assertEqual(len(rr["y"]),14);self.assertEqual((rr["y"]==0).sum(),4)
    def test_error_audit_stratified(self):
        r=fixture();p=np.full(15,-1);p[[0,10]]=1
        a=error_audit([r],[{"x":p}],"x")
        self.assertEqual(a["0->1"]["new_wrong"],1);self.assertEqual(a["2->1"]["new_wrong"],1)
        self.assertEqual(a["1->2"]["new_wrong"],0)

class WeiboTests(unittest.TestCase):
    def make(self,rows):
        td=tempfile.TemporaryDirectory();f=Path(td.name)/"events.tsv"
        f.write_text("onset\tduration\ttrial_type\tvalue\tsample\n"+"".join(f"{s/200}\t4.0\t{name}\t{v}\t{s}\n" for s,name,v in rows))
        return td,f
    def test_disjoint_people(self):
        self.assertEqual(len(w.PEOPLE),10);self.assertFalse(set(w.AUDIT)&set(w.TEST))
    def test_explicit_rest_and_ood(self):
        rows=[(w.PREFIX+i*1000,n,v) for i,(n,(v,k)) in enumerate(w.LABELS.items())]
        td,f=self.make(rows)
        try:
            z=w.labels(f,w.PREFIX+8000);self.assertEqual({t[1] for t in z},set(range(7)))
            self.assertTrue(all(pair[1]+w.WIN<=rows[i][0]+800 for i,_,pair in z))
        finally:td.cleanup()
    def test_prefix_not_scored(self):
        rows=[(0,"left_hand",3),(w.PREFIX,"rest",5),(w.PREFIX+1000,"left_hand",3),(w.PREFIX+2000,"right_hand",6)]
        td,f=self.make(rows)
        try:self.assertEqual(len(w.labels(f,w.PREFIX+3000)),3)
        finally:td.cleanup()
    def test_reject_wrong_label(self):
        td,f=self.make([(w.PREFIX,"rest",1)])
        try:
            with self.assertRaises(ValueError):w.labels(f,w.PREFIX+1000)
        finally:td.cleanup()
    def test_resampling_covariance_shape(self):
        a=np.random.default_rng(3).normal(0,10,(3,9,w.WIN))
        x=w.cov(a,np.array([True,False,True]));self.assertEqual(x.shape,(3,4,9,9));self.assertTrue(np.isnan(x[1]).all())
    def test_window_matches_duration(self):self.assertEqual(w.WIN/w.FS,1.5)
