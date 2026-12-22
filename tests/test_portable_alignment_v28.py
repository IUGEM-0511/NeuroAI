import unittest
import numpy as np
from neuroai import portable_alignment as p
from neuroai.transfer_risk import TRAIN,AUDIT,TEST

def rec(person,truth,raw,aligned):
    def x(a):
        a=np.array(a,float);return np.column_stack([1-a,a])
    return dict(person=person,truth=np.array(truth,int),raw=x(raw),aligned=x(aligned))

class PortableAlignmentTests(unittest.TestCase):
    def test_cov_shape_and_positive(self):
        rng=np.random.default_rng(42);c=p.covariances(rng.normal(size=(8,3,375)))
        self.assertEqual(c.shape,(8,4,3,3))
        self.assertTrue((np.linalg.eigvalsh(c)>0).all())
        np.testing.assert_allclose(np.trace(c,axis1=-2,axis2=-1).sum(1),1)
    def test_cov_scale_invariance(self):
        rng=np.random.default_rng(4);w=rng.normal(size=(5,3,375))
        np.testing.assert_allclose(p.covariances(w),p.covariances(w*20),rtol=1e-7,atol=1e-8)
    def test_spd_log_exp(self):
        c=np.array([[4.,1,0],[1,2,0],[0,0,1.]])
        np.testing.assert_allclose(p.spd_map(p.spd_map(c,np.log),np.exp,positive=False),c,atol=1e-12)
    def test_reference_whitening(self):
        c=np.broadcast_to(np.diag([1.,2.,3.]),(30,4,3,3))
        z=p.reference(c);np.testing.assert_allclose(z@c[0]@z,np.broadcast_to(np.eye(3),(4,3,3)),atol=1e-12)
        np.testing.assert_allclose(p.features(c,z),0,atol=1e-6)
    def test_reference_reject_insufficient(self):
        with self.assertRaises(ValueError):p.reference(np.zeros((29,4,3,3)))
    def test_cov_reject_invalid(self):
        with self.assertRaises(ValueError):p.covariances(np.zeros((2,17,375)))
    def test_prefix_boundary_250(self):
        pre,score=p.prefix_masks(np.array([14999,15000,15001,15374,15375]),250,True)
        np.testing.assert_array_equal(pre,[1,1,0,0,0])
        np.testing.assert_array_equal(score,[0,0,0,0,1])
    def test_prefix_boundary_160(self):
        pre,score=p.prefix_masks(np.array([9600,9601,9839,9840]),160,True)
        np.testing.assert_array_equal(pre,[1,0,0,0]);np.testing.assert_array_equal(score,[0,0,0,1])
    def test_subsequent_run_no_prefix(self):
        pre,score=p.prefix_masks(np.array([100,200]),160,False)
        self.assertFalse(pre.any());self.assertTrue(score.all())
    def test_missing_class_not_observed(self):
        r=rec(1,[2,3,0],[.9,.9,.9],[.9,.9,.1])
        z=p.evaluate([r],"aligned",.7)
        self.assertEqual(z["by_true"]["1"]["people"],0)
        self.assertEqual(z["by_true"]["3"]["right_outputs"],1)
        self.assertEqual(z["false_right"],1)
    def test_unknown_report_not_error(self):
        z=p.evaluate([rec(1,[-1,2,1],[.9,.9,.9],[.9,.9,.1])],"aligned",.7)
        self.assertEqual(z["unknown_right"],1);self.assertEqual(z["false_right"],0)
    def test_subject_clustered(self):
        a=rec(1,[0]*100,[.2]*100,[.9]*100);b=rec(1,[0]*50,[.2]*50,[.9]*50)
        z=p.paired([a,b],.7)["0"]
        self.assertEqual(z["added"],150);self.assertEqual(z["people"],1);self.assertEqual(z["people_new_error"],1)
    def test_select_max_gain_not_false(self):
        a=rec(1,[0,1,2,2],[.2,.2,.2,.2],[.65,.65,.8,.7])
        out=p.select([a]);self.assertEqual(out["selected"],.7)
        self.assertEqual(out["development"]["2"]["added"],2)
    def test_select_no_gain(self):
        a=rec(1,[0,1,2],[.2,.2,.9],[.2,.2,.9])
        self.assertIsNone(p.select([a])["selected"])
    def test_audit_pairs_no_person_cancellation(self):
        a=rec(1,[0,1,2],[.9,.2,.2],[.2,.2,.9]);b=rec(2,[0,1,2],[.2,.2,.2],[.9,.2,.9])
        self.assertFalse(p.audit([a,b],dict(selected=.7))["empirical"])
    def test_audit_small_sample_fails_stats(self):
        a=rec(1,[0,1,2],[.2,.2,.2],[.2,.2,.9])
        z=p.audit([a],dict(selected=.7))
        self.assertTrue(z["empirical"]);self.assertFalse(z["statistical"])
    def test_audit_empty_fails_closed(self):
        self.assertFalse(p.audit([],dict(selected=None))["statistical"])
    def test_fresh_physionet_disjoint(self):
        self.assertFalse(set(range(37,50))&set((*TRAIN,*AUDIT,*TEST,*range(50,110))))
    def test_alex_fresh_dataset_schema(self):
        from neuroai.fresh_cohort_benchmark import event_truth
        y=event_truth(np.array([768,1024,1280,1536,1792,2048]),512,[(0,1536,2)])
        np.testing.assert_array_equal(y,[-1,2,2,2,-1,-1])
if __name__=="__main__":unittest.main()
