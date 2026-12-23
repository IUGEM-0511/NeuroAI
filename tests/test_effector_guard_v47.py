import unittest
import numpy as np
from neuroai import effector_guard as g, effector_data as data, delayed_intent_data as d

def fixture(n=60,person="graz-7",date=0,run=0):
    return dict(person=person,domain=person.split("-")[0],date=date,run=run,
        x=np.zeros((n,24,5)),ok=np.ones(n,bool),y=np.repeat(np.arange(4),n//4),
        trial=np.repeat(np.arange(n//4),4) if n==60 else np.arange(n),
        phase=np.ones(n,int),tick=np.arange(n),direction=np.full(n,.8),
        left=np.full(n,.1),right=np.full(n,.8),ind_side=np.full(n,.8),
        foot=np.full(n,.1),hand=np.full(n,.8),eff_left=np.full(n,.1),
        eff_right=np.full(n,.7),right_vs_foot=np.full(n,.8))

class EffectorTests(unittest.TestCase):
    def test_disjoint_spatial_channels(self):
        x=np.random.default_rng(47).normal(size=(3,24,5));z=g.spatial_direction(x)
        x[:,[7,11,22,23],:]+=123
        np.testing.assert_array_equal(z,g.spatial_direction(x))
        self.assertEqual(z.shape,(3,18))
    def test_midline_effect(self):
        x=np.zeros((3,24,5));before=g.foot_features(x)
        x[:,9,2:]+=1
        self.assertFalse(np.array_equal(before,g.foot_features(x)))
    def test_trial_balancing_and_phase(self):
        r=fixture();r["trial"]=np.repeat(np.arange(12),5);r["y"]=np.repeat([0,1,2,3],15)
        r["phase"][:5]=d.EARLY
        x,y,p=g.trial_samples([r],cap=2)
        self.assertEqual(len(x),8);self.assertEqual(set(y),{0,1,2,3})
    def test_conflicts(self):
        r=fixture();r["ind_side"][0]=.1;r["left"][1]=.8
        self.assertEqual(np.flatnonzero(g.conflict(r)).tolist(),[0,1])
    def test_foot_and_unknown_blocked(self):
        r=fixture();r["right_vs_foot"][0]=.2;r["foot"][1]=.9;r["hand"][2]=.1
        z=g.guard(r,np.full(60,2),g.FIXED)
        np.testing.assert_array_equal(z[:4],[0,0,0,2])
    def test_no_new_or_relabeled_commands(self):
        r=fixture();p=np.tile([0,1,2],20);z=g.guard(r,p,g.FIXED)
        self.assertTrue(np.all((z==0)|(p==z)));self.assertTrue((z==2).any())
    def test_nonfinite_and_missing_config(self):
        r=fixture();r["ind_side"][0]=np.nan;r["ok"][1]=False;p=np.full(60,2)
        np.testing.assert_array_equal(g.guard(r,p,g.FIXED)[:3],[0,0,2])
        self.assertFalse(g.guard(r,p,None).any())
    def test_missing_class_no_person_head(self):
        r=fixture();r["y"][:]=0
        self.assertIsNone(g.personal_models([r])[r["person"]])
    def test_date_split(self):
        rows=[fixture(date=0,run=i) for i in range(6)]
        a,b=data.split_first_date(rows)
        self.assertEqual([r["run"] for r in a],[0,1,2,3]);self.assertEqual([r["run"] for r in b],[4,5])
        with self.assertRaises(ValueError):data.split_first_date(rows+[fixture(date=1)])
    def test_confirmation_not_old_data(self):
        q=list(data.confirm_records());self.assertEqual(len(q),30-len(data.EXCLUDED))
        self.assertEqual({r[3] for r in q},{3,4})
        self.assertFalse({r[-1] for r in q}&{r[-1] for r in d.records()})
    def test_unlabeled_drift(self):
        r=fixture();before=g.drift_vector(r);r["y"][:]=3;r["phase"][:]=0;r["trial"][:]=1
        np.testing.assert_array_equal(before,g.drift_vector(r))
    def test_past_only_drift_and_reset(self):
        rows=[fixture(date=i,run=j) for i,j in ((1,0),(1,1),(1,2),(2,0),(2,1))]
        rows[1]["x"][:]=5
        ref={rows[0]["person"]:(np.zeros(45),1.)}
        out,rec=g.drift_gate(rows,[np.ones(2,int)]*5,ref)
        self.assertEqual([r["allowed"] for r in rec],[False,True,False,False,True])
        self.assertEqual([bool(x.any()) for x in out],[False,True,False,False,True])
    def test_missing_run_and_poor_quality(self):
        rows=[fixture(date=1,run=j) for j in (0,2,3)]
        rows[1]["ok"][:]=False
        _,a=g.drift_gate(rows,[np.ones(2,int)]*3,{rows[0]["person"]:(np.zeros(45),1.)})
        self.assertFalse(any(r["allowed"] for r in a))
    def test_no_positive_calibration_means_abstain(self):
        r=fixture();a=np.zeros(len(r["ok"]),int)
        c,m=g.calibrate([r],[a],[a])
        self.assertIsNone(c);self.assertEqual(m["correct"],0)
    def test_head_training(self):
        rng=np.random.default_rng(47);r=fixture(60);r["trial"]=np.arange(60);r["x"]=rng.normal(size=(60,24,5))
        h=g.Heads([r]);z=h.score(r["x"])
        self.assertEqual(len(z["ind_side"]),60)
        for a in z.values():self.assertTrue(((a>=0)&(a<=1)).all())

if __name__=="__main__":unittest.main()
