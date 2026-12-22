"""v3.4 invariant, chronology, quality and guard tests."""
import unittest
import numpy as np
from neuroai import decoupled as d
from neuroai import device_quality as q
from neuroai import cross_day as cd
from neuroai import cho_temporal_data as cho
from neuroai import personal_calibration as pc
from neuroai import spatial_conflict as sc
from neuroai.decoupled_benchmark import match_quality

def cov(n=6):
    rng=np.random.default_rng(45)
    m=rng.normal(size=(n,2,len(cd.BANDS),cd.N,cd.N))
    return m@np.swapaxes(m,-1,-2)+.1*np.eye(cd.N)

def records():
    p=np.tile([[[.88,.89],[.87,.85],[.84,.87]]],(12,1,1))
    y=np.repeat([0,1,2],4)
    p[:4,:,0]=.1;p[4:8,:,1]=.1
    return dict(person=1,y=y,paths=p,base=np.full(12,-1),ok=np.ones(12,bool),new_verifier=np.ones((12,2))*.95,
                profile=dict(weights=np.full((2,3),1/3),thresholds=pc.ANCHOR,cal=dict(paths=p,y=y,base=np.full(12,-1),ok=np.ones(12,bool),verifier=np.ones((12,2))*.95)))

class StageTests(unittest.TestCase):
    def test_mirror_involution(self):np.testing.assert_allclose(d.mirror(d.mirror(cov())),cov())
    def test_motion_mirror_invariant(self):
        c=cov();w=d.stage_filter([(c,np.repeat([0,1,2],2),1.)],True)
        np.testing.assert_allclose(d.motion_features(c,w),d.motion_features(d.mirror(c),w),atol=1e-9)
    def test_motion_time_order(self):
        c=cov();w=d.stage_filter([(c,np.repeat([0,1,2],2),1.)],True)
        self.assertFalse(np.allclose(d.motion_features(c,w),d.motion_features(c[:,::-1],w)))
        np.testing.assert_allclose(d.motion_features(c,w,True),d.motion_features(c[:,::-1],w,True))
    def test_hand_window_order_invariant(self):
        c=cov();w=d.stage_filter([(c,np.repeat([0,1,2],2),1.)],False)
        for a,b in zip(d.hand_features(c,w),d.hand_features(c[:,::-1],w)):np.testing.assert_allclose(a,b)
    def test_hand_filter_no_idle_dependency(self):
        c=cov();y=np.repeat([0,1,2],2);v=c.copy();v[y==0]*=200
        np.testing.assert_allclose(d.stage_filter([(c,y,1.)],False),d.stage_filter([(v,y,1.)],False))
    def test_motion_filter_side_label_invariant(self):
        c=cov();y=np.repeat([0,1,2],2);v=np.where(y==0,0,3-y)
        np.testing.assert_allclose(d.stage_filter([(c,y,1.)],True),d.stage_filter([(c,v,1.)],True))
    def test_empty_features(self):
        c=cov(0);w=np.ones((4,9,4))
        self.assertEqual(d.motion_features(c,w).shape,(0,600))
        self.assertEqual(d.hand_features(c,w)[2].shape,(0,212))
    def test_different_dimensions(self):
        c=cov();w=np.ones((4,9,4))
        self.assertEqual(d.motion_features(c,w).shape[1],600)
        self.assertEqual(d.hand_features(c,w)[2].shape[1],212)

class GuardTests(unittest.TestCase):
    def test_independent_votes_need_not_share_path(self):
        p=np.array([[[.9,.1],[.9,.9],[.4,.9]]]);s=np.array([[.8,.8]])
        self.assertEqual(int(d.independent_vote(p,s,pc.ANCHOR,2)[0]),2)
        self.assertEqual(int(pc.eligible(p,s,pc.ANCHOR,2)[0]),-1)
    def test_motion_quorum(self):
        p=np.array([[[.9,.9],[.4,.9],[.4,.9]]])
        self.assertEqual(int(d.independent_vote(p,np.array([[.8,.8]]),pc.ANCHOR,2)[0]),-1)
    def test_direction_quorum(self):
        p=np.array([[[.9,.5],[.9,.9],[.9,.5]]])
        self.assertEqual(int(d.independent_vote(p,np.array([[.8,.8]]),pc.ANCHOR,2)[0]),-1)
    def test_recovery_keeps_accepted_commands(self):
        r=records();r["base"][8:]=1
        self.assertTrue((d.propose(r,pc.FIXED)[8:]==1).all())
    def test_physical_veto(self):
        r=records();r["ok"][8:]=False
        self.assertTrue((d.propose(r,pc.FIXED)[8:]==-1).all())
    def test_target_labels_do_not_change_prediction(self):
        r=records();a=d.propose(r,pc.FIXED);r["y"]=np.zeros(12,int)
        np.testing.assert_array_equal(a,d.propose(r,pc.FIXED))
    def test_missing_profile(self):
        r=records();r["profile"]=None
        np.testing.assert_array_equal(d.propose(r,pc.FIXED),r["base"])
    def test_disabled_candidate(self):
        r=records();np.testing.assert_array_equal(d.propose(r,None),r["base"])
    def test_wrong_pair_never_qualified(self):
        r=records();r["y"]=np.roll(r["y"],4);self.assertIsNone(d.select([r])["params"])
    def test_tied_side_abstention(self):
        p=np.full((1,3,2),.9);p[:,:,1]=.5
        self.assertEqual(d.independent_vote(p,np.array([[.9,.9]]),pc.ANCHOR,2)[0],-1)

class QualityTests(unittest.TestCase):
    def signal(self):
        return np.random.default_rng(79).normal(0,10,(40,cd.N,cho.WIN))
    def test_earlier_reference_support(self):self.assertIsNone(q.calibrate(self.signal()[:29]))
    def test_flat_reference_invalid(self):self.assertIsNone(q.calibrate(np.zeros_like(self.signal())))
    def test_missing_reference_invalid(self):
        x=self.signal();x[:11]=np.nan;self.assertIsNone(q.calibrate(x))
    def test_physical_not_relative(self):
        x=self.signal()*100;p=q.calibrate(x);physical,relative=q.assess(x,p)
        self.assertFalse(physical.any());self.assertGreater(relative.sum(),30)
    def test_scale_invariance(self):
        x=self.signal();a=q.assess(x,q.calibrate(x))[1];b=q.assess(x*100,q.calibrate(x*100))[1]
        np.testing.assert_array_equal(a,b)
    def test_dropout_veto(self):
        x=self.signal();p=q.calibrate(x);z=x[:2].copy();z[0,0]*=.0001
        self.assertFalse(q.assess(z,p)[1][0]);self.assertTrue(q.assess(z,p)[1][1])
    def test_channel_outlier(self):
        x=self.signal();p=q.calibrate(x);z=x[:2].copy();z[0,0]*=30
        self.assertFalse(q.assess(z,p)[1][0])
    def test_nan_veto(self):
        x=self.signal();p=q.calibrate(x);z=x[:2].copy();z[0,0,0]=np.nan
        ph,re=q.assess(z,p);self.assertFalse(ph[0]);self.assertFalse(re[0])
    def test_reference_not_updated_by_future_signal(self):
        x=self.signal();p=q.calibrate(x);before=p["p2p"].copy();q.assess(x*100,p)
        np.testing.assert_array_equal(before,p["p2p"])
    def test_limit_clipped(self):
        p=q.calibrate(self.signal());self.assertGreaterEqual(p["limit"],1.5);self.assertLessEqual(p["limit"],3.)
    def test_quality_mask_intersection(self):
        s=dict(y=np.array([0,1,2]),trial=np.arange(3),ok=np.array([False,False,False]))
        r=dict(s,ok=np.array([True,True,False]),ref_ok=True)
        z=dict(s,physical=s["ok"],prior_relative=r["ok"],relative=np.array([True,False,True]),profile_ok=True,prefix_relative=40)
        np.testing.assert_array_equal(match_quality(s,r,z)["ok"],[True,False,False])
    def test_quality_replay_mismatch(self):
        s=dict(y=np.array([0,1,2]),trial=np.arange(3),ok=np.array([False,False,False]))
        r=dict(s,ok=np.array([True,True,False]),ref_ok=True)
        z=dict(s,physical=~s["ok"],prior_relative=r["ok"],relative=np.array([True,False,True]),profile_ok=True,prefix_relative=40)
        with self.assertRaises(ValueError):match_quality(s,r,z)

class CalibrationTests(unittest.TestCase):
    def test_skip_unsupported_donor_and_normalize(self):
        from unittest.mock import patch
        supported=np.repeat([0,1,2],4)
        days=[(cov(12),supported),(cov(12),supported),(cov(4),np.zeros(4,int))]
        with patch("neuroai.decoupled.th.block",side_effect=lambda z,a,b:z):
            b=d.calibration_blocks(days,days[0],60,80)
        self.assertEqual(len(b),3);self.assertEqual([m for _,_,m in b],[.25,.25,.5])
    def test_source_requires_two_donors(self):
        from unittest.mock import patch
        z=(cov(12),np.repeat([0,1,2],4))
        with patch("neuroai.decoupled.th.block",side_effect=lambda x,a,b:x):self.assertEqual(d.calibration_blocks([z],None,60,80),[])
