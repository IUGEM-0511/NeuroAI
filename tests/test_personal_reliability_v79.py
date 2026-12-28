"""Synthetic software fixtures, not EEG results."""
import unittest
import numpy as np
from neuroai import personal_reliability as pr,evidence_reliability as er

def fixture(n=50,record="early",person=1):
    t=np.repeat(np.arange(n*2),2);y=np.repeat(np.tile([0,1],n),2);size=len(y)
    task=np.where(y==0,"OSA",np.where((t//2)%2==0,"MI","MIOSA"))
    return dict(y=y,record=np.full(size,record),trial=t,person=np.full(size,person),domain=np.full(size,"test"),
        task=task,session=np.ones(size,int),run=np.zeros(size,int))

class PersonalReliabilityTests(unittest.TestCase):
    def test_budget_five_complete_trials_per_class(self):
        r=fixture();q,f,c=pr.trial_budget(r,5)
        self.assertEqual(c,[5,5]);self.assertEqual(q.sum(),20)
        for k in np.unique(r["trial"]):
            self.assertEqual(len(set(q[r["trial"]==k])),1)
    def test_40_budget(self):
        r=fixture();q,f,c=pr.trial_budget(r,40);self.assertEqual(c,[40,40]);self.assertEqual(q.sum(),160)
    def test_unavailable_budget_not_fabricated(self):
        r=fixture(15);q,f,c=pr.trial_budget(r,40);self.assertEqual(c,[15,15]);self.assertEqual(q.sum(),60)
    def test_unsupported_budget(self):
        with self.assertRaises(ValueError):pr.trial_budget(fixture(),7)
    def test_invalid_consumes_budget(self):
        r=fixture();q,f,c=pr.trial_budget(r,5);x=np.ones((len(q),2));idx=np.flatnonzero(q)[0];x[r["trial"]==r["trial"][idx]]=np.nan
        v,t,ct=pr.trial_means(r,x,q);self.assertEqual(c,[5,5]);self.assertEqual(sum(ct),9)
    def test_folds_never_split_trial(self):
        r=fixture();q,f,c=pr.trial_budget(r,10)
        for k in np.unique(r["trial"][q]):self.assertEqual(len(set(f[r["trial"]==k])),1)
        for k in (0,1):self.assertEqual(set(r["y"][f==k]),{0,1})
    def test_task_stratified_sampling(self):
        r=fixture();q,f,c=pr.trial_budget(r,10)
        self.assertEqual(int((q&(r["task"]=="MI")).sum()),10);self.assertEqual(int((q&(r["task"]=="MIOSA")).sum()),10)
    def test_two_participants_rejected(self):
        r=fixture();r["person"][-1]=2
        with self.assertRaises(ValueError):pr.trial_budget(r,5)
    def test_mixed_trial_rejected(self):
        r=fixture();r["y"][0]=1
        with self.assertRaises(ValueError):pr.trial_budget(r,5)
    def test_partition_disjoint(self):
        pr.check_partitions(fixture(),fixture(record="held"))
        with self.assertRaises(ValueError):pr.check_partitions(fixture(),fixture())
    def test_identity_mismatch_rejected(self):
        with self.assertRaises(ValueError):pr.check_partitions(fixture(),fixture(record="held",person=2))
    def test_partial_trial_rejected(self):
        r=fixture();q,f,c=pr.trial_budget(r,5);q[np.flatnonzero(q)[0]]=False
        with self.assertRaises(ValueError):pr.trial_means(r,np.ones((len(q),2)),q)
    def test_anchored_requires_valid_per_class(self):
        r=fixture();q,f,c=pr.trial_budget(r,5);x=np.ones((len(q),2));x[r["y"]==0]=np.nan
        b,counts=pr.anchored(r,x,q,np.zeros(3),np.ones(3),3)
        self.assertIsNone(b);self.assertEqual(counts[0],0)
    def test_anchored_correct_order(self):
        r=fixture();q,f,c=pr.trial_budget(r,10);x=(2*r["y"]-1)[:,None]
        b,counts=pr.anchored(r,x,q,np.zeros(2),np.ones(2),6)
        p=pr.predict(x,b);self.assertGreater(p[r["y"]==1].mean(),p[r["y"]==0].mean())
    def test_anchored_inherited_prior(self):
        r=fixture();q,f,c=pr.trial_budget(r,10);x=np.zeros((len(q),1))
        b,_=pr.anchored(r,x,q,np.array([2.,0.]),np.ones(2),3)
        self.assertAlmostEqual(b[0],2.)
    def test_prediction_nan(self):
        p=pr.predict(np.array([[1.],[np.nan]]),np.array([1.,0.]))
        self.assertTrue(np.isfinite(p[0]));self.assertTrue(np.isnan(p[1]))
    def test_context_interaction_not_task_tag(self):
        z=np.array([[1.,2.],[1.,2.]]);p=np.array([.2,.8]);b=np.array([1.,0.,0.])
        q=pr.context_vectors(z,p,b)
        np.testing.assert_array_equal(q[:,:2],z);self.assertLess(q[0,-1],0.);self.assertGreater(q[1,-1],0.)
    def test_context_missing_motor_score_fails_closed(self):
        x=pr.context_vectors(np.ones((2,2)),[np.nan,.5],[1.,1.,0.])
        self.assertTrue(np.isnan(x[0,-2:]).all())
    def test_context_matches_frozen_prior_when_zero(self):
        z=np.random.default_rng(2).normal(size=(9,3));p=np.linspace(.2,.8,9);b=np.array([.1,.2,.3,.4])
        np.testing.assert_allclose(pr.predict(pr.context_vectors(z,p,b),np.r_[b[:-1],0.,0.,b[-1]]),pr.predict(z,b))
    def test_shuffle_preserves_complete_trials(self):
        r=fixture();q,f,c=pr.trial_budget(r,10);y=pr.split_control_labels(r,q)
        self.assertEqual(y[q].sum(),r["y"][q].sum());np.testing.assert_array_equal(y[~q],r["y"][~q])
        for k in np.unique(r["trial"][q]):self.assertEqual(len(set(y[r["trial"]==k])),1)
    def test_no_chosen_cut_no_addition(self):
        self.assertFalse(pr.apply([True],[.99],[.05],None).any())
    def test_conditional_missing_no_addition(self):
        np.testing.assert_array_equal(pr.apply([True,True],[.9,.9],[np.nan,.4],dict(rank=.7,veto=.5)),[0,1])
    def test_choose_negatives_insufficient(self):
        r=fixture(3);c=np.ones(len(r["y"]),bool);v,g=pr.choose(r,c,np.ones(len(c)),np.zeros(len(c)),set())
        self.assertIsNone(v);self.assertEqual(g,[])
    def test_arm_invalid(self):
        with self.assertRaises(ValueError):pr.arm_scores({},"invalid")
    def test_arm_counter_select(self):
        x=dict(rank=np.array([.2]),shared_counter=np.array([.5]),local_counter=np.array([.3]),conditional_counter=np.array([.4]))
        self.assertEqual(pr.arm_scores(x,"conditional_counter")[1][0],.4)

if __name__=="__main__":unittest.main()
