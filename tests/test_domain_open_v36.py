"""Domain balancing, disjoint fitting, unknown-intent guard and raw provenance."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from neuroai import domain_open as d
from neuroai import wbcic_domain_data as w
from neuroai.domain_open_benchmark import SPLITS

def fixture(domain="OpenBMI",person=1,other=False):
    y=np.repeat([0,1,2,3] if other else [0,1,2],5);n=len(y)
    x=np.random.default_rng(person).normal(size=(n,8))
    x[:,0]+=(y>0)*3;x[:,1]+=(y==2)*3
    return dict(domain=domain,person=person,y=y,motion=x,hand=x.copy())
def record(domain="x",person=1):
    y=np.repeat([0,1,2,3],4)
    s=np.column_stack([np.where(y==0,.2,.9),np.where(y==1,.1,np.where(y==2,.9,.8)),np.where(y==3,.1,.95)])
    return dict(domain=domain,person=person,y=y,ok=np.ones(len(y),bool),base=np.full(len(y),-1),stable=s,aligned=s.copy(),verify=np.ones((len(y),2))*.9)

class DomainTests(unittest.TestCase):
    def test_equal_domains(self):
        a=[fixture("a",1),fixture("a",2),fixture("b",1)]
        self.assertEqual(d.weights(a),[.25,.25,.5])
    def test_balanced_training_mass(self):
        a=[fixture("a",1),fixture("a",2),fixture("b",1,True)]
        x,y,w,domains=d.stage_arrays(a,"motion")
        self.assertAlmostEqual(w[domains=="a"].sum(),.5);self.assertAlmostEqual(w[domains=="b"].sum(),.5)
        self.assertAlmostEqual(w[y==0].sum(),.5);self.assertAlmostEqual(w[y==1].sum(),.5)
    def test_direction_excludes_rest_and_other(self):
        a=fixture("a",1,True);x,y,w,dm=d.stage_arrays([a],"hand")
        self.assertEqual(len(y),10);np.testing.assert_allclose(x,a["hand"][np.isin(a["y"],[1,2])])
    def test_targetness_not_dataset_shortcut(self):
        a=[fixture("a",1),fixture("b",2,True)]
        x,y,w,dom=d.stage_arrays(a,"target");self.assertEqual(set(dom),{"b"});self.assertEqual(len(y),15)
    def test_stable_contrast(self):
        # Column 0 has a consistent class contrast, col 1 reverses by domain.
        x=np.array([[0,0],[2,2],[0,2],[2,0]],float);y=np.array([0,1,0,1]);w=np.ones(4);dom=np.array(["a","a","b","b"])
        np.testing.assert_array_equal(d.stable_mask(x,y,w,dom,.5),[0])
    def test_stable_mask_invalid_domain(self):
        with self.assertRaises(ValueError):d.stable_mask(np.ones((2,2)),np.array([0,1]),np.ones(2),np.array(["a","b"]))
    def test_disjoint_source_splits(self):
        for sets in SPLITS.values():self.assertEqual(sum(map(len,sets)),len(set().union(*map(set,sets))))
    def test_feature_dims(self):
        c=np.broadcast_to(np.eye(9),(5,2,4,9,9)).copy();a,b=d.views(c)
        self.assertEqual(a.shape,(5,600));self.assertEqual(b.shape,(5,200))
    def test_hand_window_order(self):
        rng=np.random.default_rng(10);a=rng.normal(size=(5,2,4,9,9));c=a@np.swapaxes(a,-1,-2)+np.eye(9)
        x,h=d.views(c);z,j=d.views(c[:,::-1]);np.testing.assert_allclose(h,j);self.assertFalse(np.allclose(x,z))
    def test_empty_features(self):self.assertEqual(d.views(np.empty((0,2,4,9,9)))[0].shape,(0,600))

class GuardTests(unittest.TestCase):
    def test_ood_is_rejected(self):
        r=record();p=d.direct(r["stable"],r["ok"],target=.65)
        self.assertTrue((p[r["y"]==3]==-1).all())
    def test_motion_gate(self):
        r=record();p=d.direct(r["stable"],r["ok"],target=.65)
        self.assertTrue((p[r["y"]==0]==-1).all())
    def test_veto_no_new_command(self):
        r=record();r["base"][:]=2;p=d.veto(r)
        self.assertTrue(np.isin(p,[-1,2]).all());self.assertTrue((p[r["y"]==3]==-1).all())
    def test_accepted_never_flipped(self):
        r=record();r["base"][4:8]=2
        self.assertTrue((d.candidate(r,d.FIXED)[4:8]==2).all())
    def test_quality_rejected(self):
        r=record();r["ok"][4:8]=False;r["base"][4:8]=1
        self.assertTrue((d.candidate(r,d.FIXED)[4:8]==-1).all())
    def test_labels_not_inference(self):
        r=record();p=d.candidate(r,d.FIXED);r["y"][:]=0
        np.testing.assert_array_equal(p,d.candidate(r,d.FIXED))
    def test_ood_error_pair(self):
        r=record();p=d.direct(r["stable"],r["ok"]);v=d.changes([r],[p])
        self.assertEqual(v["other->2"]["added"],4);self.assertFalse(d.strict(v))
    def test_domain_scoped_identity(self):
        r=record("a",1);s=record("b",1)
        v=d.changes([r,s],[d.candidate(r,d.FIXED),d.candidate(s,d.FIXED)])
        self.assertEqual(v["left->1"]["people"],2)
    def test_freeze_qualified(self):
        r=record();v=d.select([r]);self.assertTrue(d.strict(v["development"]))
    def test_verifier_vetoes_high_confidence(self):
        r=record();r["verify"][4:8,0]=.1;p=d.candidate(r,d.FIXED)
        self.assertTrue((p[4:8]==-1).all())
    def test_absent_candidate(self):
        r=record();np.testing.assert_array_equal(d.candidate(r,None),r["base"])

class WbcicTests(unittest.TestCase):
    def write(self,lines):
        tmp=tempfile.TemporaryDirectory();p=Path(tmp.name)/"events.tsv"
        p.write_text("onset\tduration\ttrial_type\tvalue\n"+"\n".join(lines)+"\n");return tmp,p
    def test_new_groups(self):
        self.assertEqual(len(w.PEOPLE),11);self.assertFalse(set(w.AUDIT)&set(w.TEST))
    def test_foot_separate_from_no_cue(self):
        t,p=self.write(["65\t4\tleft_hand_grasping\t1","73\t4\tright_hand_grasping\t2","81\t4\tfoot_hooking\t3"])
        try:self.assertEqual([a[1] for a in w.labels(p,90000)],[0,1,0,2,0,3])
        finally:t.cleanup()
    def test_non_motor_marker_prevents_crossing(self):
        t,p=self.write(["65\t4\tleft_hand_grasping\t1","72\t0\ttrigger_9\t9","73\t4\tright_hand_grasping\t2","81\t4\tfoot_hooking\t3"])
        try:self.assertEqual([a[1] for a in w.labels(p,90000)],[0,1,2,0,3])
        finally:t.cleanup()
    def test_wrong_class_annotation(self):
        t,p=self.write(["65\t4\tleft_hand_grasping\t2"])
        try:
            with self.assertRaises(ValueError):w.labels(p,90000)
        finally:t.cleanup()
    def test_1000_to_250_covariance(self):
        x=np.random.default_rng(5).normal(0,10,(2,9,w.WIN))
        c=w.cov(x,np.array([True,False]));self.assertEqual(c.shape,(2,4,9,9));self.assertTrue(np.isnan(c[1]).all())
