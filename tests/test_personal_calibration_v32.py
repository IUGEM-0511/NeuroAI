import unittest
import numpy as np
from neuroai import personal_calibration as pc
from neuroai import spatial_conflict as sc
from neuroai import openbmi_calibration_data as fresh
from neuroai import openbmi_online_data as old
from neuroai.openbmi_calibration_benchmark import block, summary

def signals():
    y=np.repeat([0,1,2],12)
    s=np.column_stack([np.where(y==0,.1,.9),np.where(y==2,.9,np.where(y==1,.1,.5))])
    # First path movement strong, second poor; second hand strong, first poor.
    a=s.copy();a[:,1]=.5
    b=s.copy();b[:,0]=.5
    c=np.full_like(s,.5)
    return np.stack([a,b,c],axis=1),y

def clean(n=12):
    y=np.repeat([0,1,2],n)
    s=np.column_stack([np.where(y==0,.1,.95),np.where(y==2,.95,np.where(y==1,.05,.5))])
    return np.repeat(s[:,None,:],3,axis=1),y

def profile():
    p,y=clean()
    return dict(weights=np.full((2,3),1/3),thresholds=pc.ANCHOR.copy(),cal=dict(paths=p,y=y,
             verifier=np.full((len(y),2),.95),ok=np.ones(len(y),bool),base=np.full(len(y),-1)))

def record(person=1):
    p,y=clean()
    return dict(person=person,paths=p,y=y,profile=profile(),new_verifier=np.full((len(y),2),.95),
                base=np.full(len(y),-1),ok=np.ones(len(y),bool))

class CalibrationTests(unittest.TestCase):
    def test_stage_specific_weights(self):
        p,y=signals();w=pc.weights(p,y)
        self.assertGreater(w[0,0],w[0,1]);self.assertGreater(w[1,1],w[1,0])
        np.testing.assert_allclose(w.sum(1),1)
    def test_weight_shrinkage(self):
        p,y=signals();w=pc.weights(p,y)
        self.assertTrue((w>=1/6).all());self.assertTrue((w<=2/3).all())
    def test_equal_evidence_equal_weights(self):
        p,y=clean();np.testing.assert_allclose(pc.weights(p,y),np.full((2,3),1/3))
    def test_weight_missing_support(self):
        p,y=signals();self.assertIsNone(pc.weights(p[y!=1],y[y!=1]))
    def test_fusion_uses_separate_weights(self):
        p,y=signals();np.testing.assert_allclose(pc.fuse(p,np.array([[1,0,0],[0,1,0]])),np.column_stack([p[:,0,0],p[:,1,1]]))
    def test_reject_invalid_weights(self):
        p,_=clean()
        with self.assertRaises(ValueError):pc.fuse(p,np.ones((2,3)))
    def test_reject_nonfinite_scores(self):
        p,y=clean();p[0,0,0]=np.nan
        with self.assertRaises(ValueError):pc.weights(p,y)
    def test_reject_out_of_range_scores(self):
        p,_=clean();p[0,0,0]=1.1
        with self.assertRaises(ValueError):pc.fuse(p,np.full((2,3),1/3))
    def test_thresholds_asymmetric_and_bounded(self):
        p,y=clean();s=p[:,0,:].copy()
        s[y==1,1]=.43;s[y==2,1]=.85
        t=pc.thresholds(s,y)
        self.assertNotEqual(t[1],t[2]);self.assertTrue((t>=.55).all());self.assertTrue((t<=.95).all())
    def test_thresholds_missing_support(self):
        p,y=clean();self.assertIsNone(pc.thresholds(p[y!=2,0,:],y[y!=2]))
    def test_thresholds_missing_group_fallback(self):
        self.assertEqual(pc.choose_threshold(np.array([.9,.9]),np.array([1,1]),((1,1.),),((0,1.),),.7),.7)
    def test_decode_motion_then_asymmetric_hand(self):
        s=np.array([[.4,.99],[.8,.75],[.8,.25],[.8,.5]])
        np.testing.assert_array_equal(pc.decode(s,[.7,.7,.8]),[-1,-1,1,-1])
    def test_decode_disallows_overlap(self):
        with self.assertRaises(ValueError):pc.decode(np.array([[.8,.5]]),[.7,.5,.5])
    def test_consensus_requires_distinct_voters(self):
        p=np.array([[[.9,.95],[.9,.4],[.9,.95]]]);s=p.mean(1)
        np.testing.assert_array_equal(pc.eligible(p,s,[.7,.6,.6],2),[2])
        np.testing.assert_array_equal(pc.eligible(p,s,[.7,.6,.6],3),[-1])
    def test_exact_half_abstains(self):
        p=np.array([[[.95,1.],[.95,.5],[.95,.5]]]);s=p.mean(1)
        np.testing.assert_array_equal(pc.eligible(p,s,[.7,.6,.6],2),[-1])
    def test_invalid_consensus(self):
        p,_=clean()
        with self.assertRaises(ValueError):pc.eligible(p,p.mean(1),pc.ANCHOR,1)
    def test_local_negative_raises_floor(self):
        a=profile();c=a["cal"];i=np.flatnonzero(c["y"]==0)[0]
        c["paths"][i,:,0]=.95;c["paths"][i,:,1]=.95;c["verifier"][i,1]=.87
        f=pc.verifier_floors(c,a["weights"],a["thresholds"],pc.FIXED)
        self.assertGreater(f[1],.87);self.assertEqual(f[0],.8)
    def test_floor_disables_when_false_equal_true(self):
        a=profile();c=a["cal"];i=np.flatnonzero(c["y"]==0)[0]
        c["paths"][i,:,0]=.95;c["paths"][i,:,1]=.95
        f=pc.verifier_floors(c,a["weights"],a["thresholds"],pc.FIXED)
        self.assertTrue(np.isinf(f[1]))
    def test_no_calibration_no_policy(self):
        self.assertIsNone(pc.policy(None,pc.FIXED));self.assertIsNone(pc.policy(profile(),None))
    def test_calibration_requires_positive_recovery(self):
        a=profile();a["cal"]["base"][a["cal"]["y"]==1]=1
        p=pc.policy(a,pc.FIXED);self.assertTrue(np.isinf(p["floors"][0]))
    def test_recovers_both_hands(self):
        r=record();p=pc.propose(r,pc.FIXED)
        np.testing.assert_array_equal(p,np.where(r["y"]==0,-1,r["y"]))
    def test_does_not_flip_accepted(self):
        r=record();r["base"][r["y"]==2]=1;p=pc.propose(r,pc.FIXED)
        self.assertTrue((p[r["y"]==2]==1).all())
    def test_never_recovers_bad_quality(self):
        r=record();r["ok"][r["y"]==2]=False
        self.assertTrue((pc.propose(r,pc.FIXED)[r["y"]==2]==-1).all())
    def test_verifier_rejects_insufficient(self):
        r=record();r["new_verifier"][:]=.2
        np.testing.assert_array_equal(pc.propose(r,pc.FIXED),r["base"])
    def test_label_free_execution(self):
        r=record();x=pc.propose(r,pc.FIXED)
        r["y"][:]=2
        np.testing.assert_array_equal(pc.propose(r,pc.FIXED),x)
    def test_selection_strict(self):
        r=record();f=pc.select([r]);self.assertIsNotNone(f["params"])
        self.assertTrue(sc.strict(f["development"]))
    def test_screen_never_claims_release(self):
        r=record();x=pc.screen([r],pc.select([r])["params"])
        self.assertTrue(x["empirical"]);self.assertFalse(x["promoted"])
    def test_no_policy_no_promotion(self):
        self.assertFalse(pc.screen([record()],None)["promoted"])
    def test_unseen_record_cohorts_disjoint(self):
        self.assertEqual(len(fresh.PEOPLE),24);self.assertFalse(set(fresh.PEOPLE)&set(old.PEOPLE))
        self.assertFalse(set(fresh.AUDIT)&set(fresh.TEST))
    def test_old_downloader_rejects_new_ids_by_default(self):
        with self.assertRaises(ValueError):old.prefix(fresh.PEOPLE[0],2)
        self.assertIn("run-4",old.prefix(fresh.PEOPLE[0],2,fresh.PEOPLE))
    def test_chronological_trial_mask(self):
        t=np.arange(100);z=dict(ok=np.ones(100,bool),trial=t,y=t,
            c=np.broadcast_to(np.eye(9),(100,2,4,9,9)),ref=np.broadcast_to(np.eye(9),(4,9,9)))
        _,m=block(z,60,80);_,c=block(z,80,100)
        np.testing.assert_array_equal(m,np.arange(60,80))
        np.testing.assert_array_equal(c,np.arange(80,100))
        self.assertFalse(set(m)&set(c))
