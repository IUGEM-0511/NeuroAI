import unittest
import numpy as np
from neuroai import temporal_hard as th
from neuroai import cho_temporal_data as cho
from neuroai import spatial_conflict as sc
from neuroai import personal_calibration as pc
from neuroai.temporal_hard_benchmark import predict,screen

def cov(n=36):
    rng=np.random.default_rng(9)
    x=rng.normal(size=(n,2,4,9,9))
    return x@np.swapaxes(x,-1,-2)+np.eye(9)*.4
def feat():
    c=cov();y=np.repeat([0,1,2],12);w=sc.filters(sc.class_means(c,y));return c,y,w
def test_record():
    y=np.repeat([0,1,2],6)
    m=np.where(y==0,.2,.95);h=np.where(y==1,.05,np.where(y==2,.95,.5))
    s=np.column_stack([m,h])
    p=np.repeat(s[:,None,:],3,axis=1);ok=np.ones(len(y),bool);base=np.full(len(y),-1)
    v=np.full((len(y),2),.95)
    profile=dict(weights=np.full((2,3),1/3),thresholds=pc.ANCHOR,cal=dict(paths=p.copy(),y=y.copy(),ok=ok.copy(),base=base.copy(),verifier=v.copy()))
    return dict(person=1,y=y,ok=ok,base=base,paths=p,new_verifier=v,profile=profile,scores={k:s for k in ("mean","temporal","hard","mix")})
class DescriptorTests(unittest.TestCase):
    def test_temporal_shape(self):
        c,y,w=feat();a=th.descriptors(c,w,False);b=th.descriptors(c,w,True)
        self.assertEqual(a.shape,(36,224));self.assertEqual(b.shape,(36,672))
        self.assertTrue(np.isfinite(b).all())
    def test_average_same_under_time_swap(self):
        c,y,w=feat();np.testing.assert_allclose(th.descriptors(c,w,False),th.descriptors(c[:,::-1],w,False))
    def test_delta_sign_under_time_swap(self):
        c,y,w=feat();a=th.descriptors(c,w,True);b=th.descriptors(c[:,::-1],w,True)
        np.testing.assert_allclose(a[:,224:448],-b[:,224:448])
        np.testing.assert_allclose(a[:,448:],b[:,448:])
    def test_identical_windows_have_zero_delta(self):
        c,y,w=feat();c[:,1]=c[:,0];np.testing.assert_allclose(th.descriptors(c,w,True)[:,224:],0)
    def test_mean_component_same(self):
        c,y,w=feat();np.testing.assert_allclose(th.descriptors(c,w,True)[:,:224],th.descriptors(c,w,False))
    def test_empty_valid_set(self):
        c,y,w=feat();self.assertEqual(th.descriptors(c[:0],w,True).shape,(0,672))
    def test_movement_difficulty_both_sides(self):
        y=np.array([0,1,2]);s=np.array([[.9,.2],[.1,.8],[.2,.1]])
        d=th.difficulty(y,s);np.testing.assert_allclose(d[:,0],[.9,.9,.8])
        np.testing.assert_allclose(d[:,1],[0,.8,.9])
    def test_easy_samples_low_difficulty(self):
        y=np.array([0,1,2]);s=np.array([[.1,.2],[.9,.1],[.8,.9]])
        np.testing.assert_allclose(th.difficulty(y,s),[[.1,0],[.1,.1],[.2,.1]])
    def test_invalid_scores(self):
        with self.assertRaises(ValueError):th.difficulty(np.array([2]),np.array([[1.2,.2]]))
    def test_invalid_label(self):
        with self.assertRaises(ValueError):th.difficulty(np.array([3]),np.array([[.5,.5]]))
    def test_weights_are_stage_specific(self):
        x=np.arange(18).reshape(6,3);y=np.repeat([0,1,2],2)
        d=np.array([[.9,0],[.1,0],[.8,.1],[.1,.8],[.9,.1],[.1,.9]])
        e=np.ones(6,bool)
        _,_,wm=th.stage_training([(x,y,1,d,e)],0,True)
        _,_,wh=th.stage_training([(x,y,1,d,e)],1,True)
        self.assertGreater(wm[2],wm[3]);self.assertLess(wh[0],wh[1])
    def test_early_examples_not_hard_weighted(self):
        x=np.arange(18).reshape(6,3);y=np.repeat([0,1,2],2)
        d=np.ones((6,2));e=np.zeros(6,bool)
        _,_,a=th.stage_training([(x,y,1,d,e)],0,True)
        _,_,b=th.stage_training([(x,y,1,d,e)],0,False)
        np.testing.assert_allclose(a,b)
    def test_per_class_mass_preserved_after_mix(self):
        x=np.arange(18).reshape(6,3);y=np.repeat([0,1,2],2)
        d=np.ones((6,2));e=np.ones(6,bool)
        X,Y,W=th.stage_training([(x,y,1.,d,e)],0,True,True)
        self.assertGreater(len(X),len(x));self.assertAlmostEqual(W[Y==0].sum(),.5)
        self.assertAlmostEqual(W[Y==1].sum(),.5)
    def test_two_people_mass(self):
        x=np.arange(18).reshape(6,3);y=np.repeat([0,1,2],2);d=np.ones((6,2));e=np.zeros(6,bool)
        _,_,w=th.stage_training([(x,y,.4,d,e),(x+100,y,.6,d,e)],0,True)
        self.assertAlmostEqual(w[:6].sum(),.4);self.assertAlmostEqual(w[6:].sum(),.6)
    def test_mix_requires_eligible_hard_anchor(self):
        s,i=th.class_mix(np.array([[0.,0.],[1.,1.]]),np.array([1.,1.]),np.zeros(2,bool))
        self.assertEqual(len(s),0);self.assertEqual(len(i),0)
    def test_mix_between_anchor_and_same_class_neighbor(self):
        x=np.array([[0.,0.],[4.,4.]])
        s,i=th.class_mix(x,np.array([.9,.1]),np.array([True,False]))
        np.testing.assert_allclose(s,[[1.,1.]])
        np.testing.assert_array_equal(i,[0])
    def test_no_mix_single_example(self):
        s,_=th.class_mix(np.array([[1.,1.]]),np.array([.9]),np.array([True]))
        self.assertEqual(len(s),0)
    def test_mix_does_not_use_easy_anchor(self):
        s,_=th.class_mix(np.array([[1.,1.],[3.,3.]]),np.array([.1,.2]),np.ones(2,bool))
        self.assertEqual(len(s),0)
    def test_fit_missing_stratum(self):
        x=np.ones((3,2));y=np.array([0,1,1])
        with self.assertRaises(ValueError):th.stage_training([(x,y,1,np.zeros((3,2)),np.ones(3,bool))],0)
    def test_trial_split_no_overlap(self):
        c=cov(100);t=np.arange(100);z=dict(c=c,ok=np.ones(100,bool),trial=t,y=t,ref=np.broadcast_to(np.eye(9),(4,9,9)))
        _,a=th.block(z,0,40);_,b=th.block(z,40,60);_,d=th.block(z,60,80);_,f=th.block(z,80,100)
        self.assertEqual([len(i) for i in (a,b,d,f)],[40,20,20,20]);self.assertEqual(len(set(np.r_[a,b,d,f])),100)
class GuardTests(unittest.TestCase):
    def test_candidate_preserves_existing(self):
        r=test_record();r["base"][r["y"]==2]=1
        z=pc.propose(r,pc.FIXED);self.assertTrue((z[r["y"]==2]==1).all())
    def test_invalid_quality_always_reject(self):
        r=test_record();r["ok"][r["y"]==1]=False
        z=pc.propose(r,pc.FIXED);self.assertTrue((z[r["y"]==1]==-1).all())
    def test_prediction_independent_of_test_labels(self):
        r=test_record();a=predict(r,{"params":pc.FIXED})
        r["y"][:]=0
        b=predict(r,{"params":pc.FIXED})
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    def test_missing_profile_falls_back(self):
        r=test_record();r["profile"]=None;r["base"][r["y"]==2]=2
        z=predict(r,{"params":pc.FIXED})
        for k in z:np.testing.assert_array_equal(z[k],r["base"])
    def test_no_development_candidate_no_promotion(self):
        s=screen([test_record()],{"params":None},True);self.assertFalse(s["statistical"]);self.assertFalse(s["promoted"])
    def test_small_fresh_subject_count_not_statistical_pass(self):
        s=screen([test_record()],{"params":pc.FIXED},True);self.assertTrue(s["empirical"]);self.assertFalse(s["statistical"])
    def test_old_subject_cohort_no_statistical_pass(self):
        s=screen([test_record()],{"params":pc.FIXED},False);self.assertFalse(s["statistical"])
class ChoDataTests(unittest.TestCase):
    def test_fresh_groups_disjoint(self):
        self.assertEqual(len(cho.PEOPLE),52);self.assertEqual(len(cho.AUDIT),42);self.assertEqual(len(cho.TEST),10)
        self.assertFalse(set(cho.AUDIT)&set(cho.TEST))
    def test_invalid_identity(self):
        with self.assertRaises(ValueError):cho.prefix(0)
    def test_segments_after_prefix(self):
        a=cho.PREFIX+4*cho.FS
        z=cho.starts([(a,1),(a+7*cho.FS,2)],a+10*cho.FS)
        self.assertEqual([v for _,v,_ in z],[0,1,0,2])
        for _,_,pair in z:self.assertGreaterEqual(pair[0],cho.PREFIX)
    def test_no_polar_gap_crossing(self):
        a=cho.PREFIX+4*cho.FS
        z=cho.starts([(a,1),(a+4*cho.FS,2)],a+8*cho.FS)
        self.assertEqual([v for _,v,_ in z],[0,1,2])
    def test_full_window_only(self):
        a=cho.PREFIX+cho.FS
        with self.assertRaises(ValueError):cho.starts([(a,1)],a+cho.FS)
    def test_cho_sampling_match(self):
        rng=np.random.default_rng(1);x=rng.normal(0,5,size=(9,1536))
        c,ok=cho.windows(x,[0,768]);self.assertEqual(c.shape,(2,4,9,9));self.assertTrue(ok.all())
    def test_flat_signal_rejected(self):
        c,ok=cho.windows(np.zeros((9,768)),[0]);self.assertFalse(ok[0]);self.assertTrue(np.isnan(c).all())
    def test_extreme_signal_rejected(self):
        x=np.ones((9,768));x[:,0]=400
        _,ok=cho.windows(x,[0]);self.assertFalse(ok[0])
    def test_relative_scale_is_homogeneous(self):
        x=np.random.default_rng(950).normal(size=(9,cho.PREFIX))
        self.assertAlmostEqual(cho.relative_scale(x*8),8*cho.relative_scale(x))
    def test_relative_scale_requires_finite_support_and_variation(self):
        self.assertIsNone(cho.relative_scale(np.zeros((9,cho.PREFIX))))
        x=np.ones((9,cho.PREFIX));x[:,:12*cho.WIN]=np.nan
        self.assertIsNone(cho.relative_scale(x))
    def test_relative_scaling_does_not_change_strict_check(self):
        x=np.random.default_rng(950).normal(size=(9,cho.PREFIX))*500
        _,strict=cho.windows(x,[0]);_,relative=cho.windows(x*100/cho.relative_scale(x),[0])
        self.assertFalse(strict[0]);self.assertTrue(relative[0])
