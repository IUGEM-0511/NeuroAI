import unittest
import numpy as np
from neuroai import spatial_conflict as sc
from neuroai import cross_day as cd
from neuroai import openbmi_online_data as online

def synthetic(n=12):
    rng=np.random.default_rng(8);y=np.tile([0,1,2],n//3)
    c=np.broadcast_to(np.eye(cd.N),(n,2,sc.B,cd.N,cd.N)).copy()
    for i,k in enumerate(y):
        c[i,:,:,k,k]+=3+rng.uniform(0,1)
    return c,y

def record(p,y,base,a,b,v,ok=None):
    return dict(person=p,y=np.array(y),base=np.array(base),personal=np.array(a,float),tangent=np.array(b,float),
                verifier=np.array(v,float),ok=np.ones(len(y),bool) if ok is None else np.array(ok,bool),available=True)

class SpatialConflictTests(unittest.TestCase):
    def test_covariance_normalized(self):
        c,_=synthetic()
        z=sc.normalized(c)
        np.testing.assert_allclose(np.trace(z,axis1=-2,axis2=-1),1)
    def test_filter_shape_finite(self):
        c,y=synthetic();w=sc.filters(sc.class_means(c,y))
        self.assertEqual(w.shape,(2,4,9,4));self.assertTrue(np.isfinite(w).all())
    def test_csp_features_finite_shape(self):
        c,y=synthetic();x=sc.csp_features(c,sc.filters(sc.class_means(c,y)))
        self.assertEqual(x.shape,(len(y),32));self.assertTrue(np.isfinite(x).all())
    def test_csp_scale_invariant(self):
        c,y=synthetic();w=sc.filters(sc.class_means(c,y))
        np.testing.assert_allclose(sc.csp_features(c,w),sc.csp_features(c*100,w),atol=1e-12)
    def test_hand_filter_discriminates_synthetic(self):
        c,y=synthetic();w=sc.filters(sc.class_means(c,y));x=sc.csp_features(c,w)
        # largest eigen-direction of right-vs-left distinguishes classes
        self.assertGreater(x[y==2,19].mean(),x[y==1,19].mean())
    def test_missing_training_class(self):
        c,y=synthetic()
        with self.assertRaises(ValueError):sc.class_means(c[y!=1],y[y!=1])
    def test_empty_covariances(self):
        c,y=synthetic();w=sc.filters(sc.class_means(c,y))
        self.assertEqual(sc.csp_features(c[:0],w).shape,(0,32))
        self.assertEqual(sc.tangent(c[:0]).shape,(0,180))
    def test_decode_movement_and_hand_thresholds(self):
        s=np.array([[.6,.99],[.9,.8],[.9,.1],[.9,.5]])
        np.testing.assert_array_equal(sc.decode(s),[-1,2,1,-1])
    def test_symmetric_recovery_never_flip(self):
        a=np.array([[.9,.1],[.9,.9],[.9,.9],[.9,.1]])
        p=sc.guard(np.array([-1,-1,1,2]),a,a,np.ones((4,2)),np.ones(4,bool),sc.FIXED)
        np.testing.assert_array_equal(p,[1,2,1,2])
    def test_conflict_refuses_recovery(self):
        a=np.array([[.9,.9]]);b=np.array([[.9,.1]])
        np.testing.assert_array_equal(sc.guard(np.array([-1]),a,b,np.ones((1,2)),np.ones(1,bool),sc.FIXED),[-1])
    def test_quality_rejection_never_recover(self):
        a=np.array([[.9,.9]])
        np.testing.assert_array_equal(sc.guard(np.array([-1]),a,a,np.ones((1,2)),np.zeros(1,bool),sc.FIXED),[-1])
    def test_veto_conflict_low_verifier(self):
        a=np.array([[.9,.9]])
        np.testing.assert_array_equal(sc.guard(np.array([1]),a,a,np.zeros((1,2)),np.ones(1,bool),sc.FIXED),[-1])
    def test_verifier_must_pass(self):
        a=np.array([[.9,.9]])
        np.testing.assert_array_equal(sc.guard(np.array([-1]),a,a,np.zeros((1,2)),np.ones(1,bool),sc.FIXED),[-1])
    def test_strict_four_pairs(self):
        r=record(1,[0,0,1,1,2,2],[-1]*6,[[.9,.1]]*6,[[.9,.1]]*6,[[1,1]]*6)
        d=sc.paired([r],[np.array([1,2,1,2,1,2])])
        self.assertFalse(sc.strict(d))
        for key in ("0->1","0->2","1->2","2->1"):self.assertEqual(d[key]["added"],1)
    def test_left_loss_blocks_positive_right_gain(self):
        r=record(1,[0,1,2],[-1,1,-1],[[.9,.9]]*3,[[.9,.9]]*3,[[1,1]]*3)
        d=sc.paired([r],[np.array([-1,-1,2])]);self.assertFalse(sc.strict(d))
    def test_net_gain_no_new_errors(self):
        r=record(1,[0,1,2],[-1,-1,-1],[[.1,.5],[.9,.1],[.9,.9]],[[.1,.5],[.9,.1],[.9,.9]],[[1,1]]*3)
        f=sc.select([r]);self.assertIsNotNone(f["params"]);self.assertTrue(sc.strict(f["development"]))
    def test_no_fresh_people_always_no_release(self):
        r=record(1,[0,1,2],[-1,-1,-1],[[.1,.5],[.9,.1],[.9,.9]],[[.1,.5],[.9,.1],[.9,.9]],[[1,1]]*3)
        self.assertFalse(sc.audit([r],sc.select([r]))["statistical"])
    def test_duplicate_person_rejected(self):
        r=record(1,[0,1,2],[-1]*3,[[.9,.9]]*3,[[.9,.9]]*3,[[1,1]]*3)
        with self.assertRaises(ValueError):sc.paired([r,r],[r["base"],r["base"]])
    def test_unavailable_fallback(self):
        r=record(1,[0,1,2],[-1,1,-1],[[.9,.9]]*3,[[.9,.9]]*3,[[1,1]]*3);r["available"]=False
        np.testing.assert_array_equal(sc.propose(r,sc.FIXED),r["base"])
    def test_auc_perfect(self):
        self.assertEqual(sc.auc(np.array([1,1,2,2,0]),np.ones(5,bool),np.array([.1,.2,.8,.9,.99])),1)
    def test_online_run_identity(self):
        self.assertEqual(len(online.PEOPLE),18)
        self.assertIn("acq-test_run-4",online.prefix(49,2))
        with self.assertRaises(ValueError):online.prefix(49,1)
        self.assertFalse(set(online.AUDIT)&set(online.TEST))
    def test_two_stage_train_fit(self):
        c,y=synthetic(30);w=sc.filters(sc.class_means(c,y));x=sc.csp_features(c,w)
        model=sc.fit_two([(x,y,1)])
        self.assertEqual(sc.scores(model,x).shape,(30,2))

if __name__=="__main__":unittest.main()

class PublicExportTests(unittest.TestCase):
    def test_aggregate_export_drops_participant_rows(self):
        from neuroai.openbmi_spatial_benchmark import public_summary
        names=("source","development","retrospective_audit","retrospective_test","online_audit","online_test")
        raw={"protocol":{k:[13,14] for k in names},
             "data":{"online_days":[{"person":13,"segments":3,"valid":2}]},
             "online_combined":{"people":2,"by_person":[{"person":13,"auc":.7}],"methods":{"correct":5}}}
        out=public_summary(raw)
        self.assertEqual(out["data"],{"segments":3,"quality_rejected":1})
        self.assertEqual(out["online_combined"],{"people":2,"methods":{"correct":5}})
        self.assertEqual(out["protocol"],{k+"_people":2 for k in names})
        self.assertIn("by_person",raw["online_combined"])
