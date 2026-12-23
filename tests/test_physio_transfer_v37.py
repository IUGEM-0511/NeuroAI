import unittest
import numpy as np
from neuroai import physio_transfer as m
from neuroai import physio_transfer_benchmark as b
from neuroai import cross_day as cd

def eye(n=20):
    return np.broadcast_to(np.eye(cd.N),(n,2,len(cd.BANDS),cd.N,cd.N)).copy()
def record(n=40):
    return dict(domain="A",p=1,c=eye(n),y=np.arange(n)%3,trial=np.repeat(np.arange(n//2),2),ok=np.ones(n,bool),
                ref=np.broadcast_to(np.eye(cd.N),(4,9,9)).copy(),ref_ok=True)
class GeometryTests(unittest.TestCase):
    def test_whole_trial_budget(self):
        a,l=m.split_trials(np.repeat(np.arange(20),2))
        self.assertEqual(a.sum(),20);self.assertFalse((a&l).any());self.assertTrue((a|l).all())
    def test_unordered_trial_ids(self):
        a,_=m.split_trials([10,2,0,2,0],2)
        self.assertEqual(a.tolist(),[False,True,True,True,True])
    def test_no_extension_bad_quality(self):
        z=record();z["ok"][:20]=False;f=m.features(z)
        self.assertFalse(f["adapted"]);self.assertEqual(f["early_valid"],0);self.assertEqual(f["ok"].sum(),20)
    def test_quality_never_overridden(self):
        z=record();z["ok"][25]=False;f=m.features(z)
        self.assertFalse(f["ok"][25])
    def test_missing_ref(self):
        z=record();z["ref_ok"]=False;f=m.features(z)
        self.assertFalse(f["ok"].any());self.assertFalse(f["adapted"])
    def test_airm_diagonal(self):
        a=np.broadcast_to(np.eye(9),(2,4,9,9)).copy();a[1]*=4
        np.testing.assert_allclose(m.affine_mean(a),a[0]*2,rtol=1e-6)
    def test_airm_congruence(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(8,4,9,9));a=x@x.swapaxes(-1,-2)+np.eye(9)
        g=rng.normal(size=(9,9))+3*np.eye(9)
        np.testing.assert_allclose(m.affine_mean(g@a@g.T),g@m.affine_mean(a)@g.T,rtol=2e-5,atol=2e-5)
    def test_non_spd_rejected(self):
        a=np.broadcast_to(np.eye(9),(2,4,9,9)).copy();a[0,0,0,0]=-1
        with self.assertRaises(ValueError):m.affine_mean(a)
    def test_invalid_shape(self):
        with self.assertRaises(ValueError):m.affine_mean(np.zeros((1,2,2)))
    def test_alignment_only_early(self):
        z=record();e,l=m.split_trials(z["trial"]);z["c"][e]*=4
        a,used=m.prefix_alignment(z["c"],z["ref"],e,z["ok"])
        z["c"][l]*=99
        d,used2=m.prefix_alignment(z["c"],z["ref"],e,z["ok"])
        self.assertTrue(used and used2);np.testing.assert_array_equal(a,d)
        np.testing.assert_allclose(a,z["ref"]*4**(-m.SHRINK/2))
    def test_early_labels_do_not_change_features(self):
        z=record();a=m.features(z);z["y"][:]=6;g=m.features(z)
        for name,parts in a["views"].items():
            for i,v in enumerate(parts):np.testing.assert_array_equal(v,g["views"][name][i])
    def test_future_mutation_does_not_change_early_alignment(self):
        z=record();e,_=m.split_trials(z["trial"])
        a,_=m.prefix_alignment(z["c"],z["ref"],e,z["ok"]);z["c"][-1]*=10
        v,_=m.prefix_alignment(z["c"],z["ref"],e,z["ok"]);np.testing.assert_array_equal(a,v)
    def test_motion_mirror_invariance(self):
        rng=np.random.default_rng(5);c=eye(3);c[...,4,4]*=2;c[...,6,6]*=.5
        ref=np.broadcast_to(np.eye(9),(4,9,9));g,h=m.geometry(c,ref);x,y=m.geometry(m.dc.mirror(c),ref)
        np.testing.assert_allclose(g,x);self.assertFalse(np.allclose(h,y))
        g,h=m.physiology(c,ref);x,y=m.physiology(m.dc.mirror(c),ref)
        np.testing.assert_allclose(g,x);self.assertFalse(np.allclose(h,y))
    def test_physiology_prefix_relative_scale(self):
        c=eye(3);ref=np.broadcast_to(np.eye(9),(4,9,9));a=m.physiology(c,ref)
        z=m.physiology(c*4,ref*.5)
        for x,y in zip(a,z):np.testing.assert_allclose(x,y)
    def test_movement_and_hand_dimensions(self):
        f=m.features(record())
        for a,c in f["views"].values():
            self.assertEqual(a.shape[0],20);self.assertEqual(c.shape[0],20);self.assertTrue(np.isfinite(a).all());self.assertTrue(np.isfinite(c).all())

class RiskTests(unittest.TestCase):
    def test_no_subtype_pseudonegative(self):
        q=dict(domain="x",person=1,y=np.array([1,2,3,4]),hand=np.arange(8).reshape(4,2))
        w=dict(domain="y",person=2,y=np.array([1,2,3,3]),hand=np.ones((4,2))*999)
        a=m.subtype_arrays([q,w],4);self.assertEqual(len(a[0]),4);self.assertFalse((a[0]==999).any())
    def test_missing_subtype_not_fitted(self):
        q=dict(domain="x",person=1,y=np.array([1,2,3]),hand=np.ones((3,2)))
        self.assertIsNone(m.subtype_arrays([q],6))
    def test_guard_unknown(self):
        s=np.array([[.9,.9,.9],[.9,.9,.9]])
        u=np.array([[.9,0,0,0],[.2,0,0,0]])
        np.testing.assert_array_equal(m.commands(s,u,np.ones(2,bool),(.7,.7,.5,.65,.5),np.ones((2,2))),[-1,2])
    def test_guard_error_verifier(self):
        s=np.array([[.9,.9,.9]])
        np.testing.assert_array_equal(m.commands(s,np.zeros((1,4)),np.ones(1,bool),(.7,.7,.5,.65,.5),np.zeros((1,2))),[-1])
    def test_no_flip(self):
        s=np.array([[.9,.9,.9],[.9,.9,.9]])
        np.testing.assert_array_equal(m.recover(np.array([1,-1]),s,np.zeros((2,4)),np.ones(2,bool),np.ones((2,2)),(.7,.7,.5,.65,.5)),[1,2])
    def test_quality_in_recovery(self):
        s=np.array([[.9,.9,.9]])
        np.testing.assert_array_equal(m.recover(np.array([-1]),s,np.zeros((1,4)),np.zeros(1,bool),np.ones((1,2)),(.7,.7,.5,.65,.5)),[-1])
    def test_unknown_class_errors_distinct(self):
        r=dict(y=np.array([3,4,5,6]),s=np.tile([.9,.9,.9],(4,1)),u=np.zeros((4,4)),ok=np.ones(4,bool),v=np.ones((4,2)))
        d=b.strict_changes([r],[np.full(4,-1)],(.7,.7,.5,.65,.5))
        self.assertEqual([d[f"{k}->2"]["added"] for k in range(3,7)],[1]*4)
        self.assertFalse(b.eligible(d))
    def test_strict_gain(self):
        r=dict(y=np.array([1,2]),s=np.array([[.9,.1,.9],[.9,.9,.9]]),u=np.zeros((2,4)),ok=np.ones(2,bool),v=np.ones((2,2)))
        d=b.strict_changes([r],[np.full(2,-1)],(.7,.7,.5,.65,.5));self.assertTrue(b.eligible(d))
        self.assertIsNotNone(b.select([r],[np.full(2,-1)])["params"])
    def test_strict_empty_reject(self):
        r=dict(y=np.array([2]),s=np.array([[.9,.9,.9]]),u=np.zeros((1,4)),ok=np.zeros(1,bool),v=np.ones((1,2)))
        self.assertIsNone(b.select([r],[np.full(1,-1)])["params"])
if __name__=="__main__":unittest.main()
