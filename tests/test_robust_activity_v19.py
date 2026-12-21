import unittest
import numpy as np
from neuroai.command_data import RATE,WINDOW,CHANNELS
from neuroai.robust_activity import (floor_spectral,mixed_artifact,RobustReference,robust_features,fit_consistent,
                                     dynamic_decisions,choose_dynamic)

class RobustActivityTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.w=self.rng.normal(0,5,(36,len(CHANNELS),WINDOW)).astype(np.float32)
        self.p=floor_spectral(self.w);self.diag=self.rng.normal(size=(36,4))
        self.ref=RobustReference.fit(self.p,self.diag)
    def test_noise_floor_finite_and_common_mode_invariant(self):
        common=self.rng.normal(0,50,(len(self.w),1,WINDOW))
        np.testing.assert_allclose(self.p,floor_spectral(self.w+common),atol=1e-5)
        self.assertEqual(self.p.shape,(36,90));self.assertTrue(np.isfinite(self.p).all())
    def test_noise_floor_reject_invalid(self):
        with self.assertRaises(ValueError):floor_spectral(np.zeros((1,17,375)))
    def test_mixed_artifact_reproducible(self):
        a=mixed_artifact(2000,np.random.default_rng(2));b=mixed_artifact(2000,np.random.default_rng(2))
        np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,(2000,17))
        self.assertFalse(np.array_equal(a,mixed_artifact(2000,np.random.default_rng(3))))
    def test_severity_bounded_and_monotone(self):
        d=np.vstack([self.ref.low,self.ref.high,self.ref.high+100])
        v=self.ref.severity(d);self.assertTrue((np.diff(v)>=0).all());self.assertEqual(v[-1],1)
    def test_features_causal_and_reset(self):
        ok=np.array([True,True,False,True,True]);z=self.rng.normal(size=(4,855))
        p=self.p[:4].copy()
        x=robust_features(z,p,ok,self.ref)
        z2=z.copy();z2[3]+=100;p2=p.copy();p2[3]+=100
        np.testing.assert_allclose(x[:3],robust_features(z2,p2,ok,self.ref)[:3])
        z2=z.copy();z2[:2]+=100
        np.testing.assert_allclose(x[2:],robust_features(z2,p,ok,self.ref)[2:])
    def test_consistency_shrinks_perturbation_direction(self):
        x=self.rng.normal(size=(120,3));y=(x[:,0]+.4*x[:,1]>0).astype(int)
        b=x.copy();b[:,0]+=self.rng.normal(0,5,len(x))
        t=x.copy();r=self.rng.normal(size=(30,3))
        a=fit_consistent(x,y,t,y,r,x,b,penalty=0)
        c=fit_consistent(x,y,t,y,r,x,b,penalty=4)
        self.assertLess(np.linalg.norm(c.transform[:,0]),np.linalg.norm(a.transform[:,0]))
        self.assertTrue(np.isfinite(c.predict(x)).all());np.testing.assert_allclose(c.predict(x).sum(1),1)
    def test_mismatched_pair_rejected(self):
        x=self.rng.normal(size=(12,3));y=np.tile([0,1],6)
        with self.assertRaises(ValueError):fit_consistent(x,y,x,y,x,x,x[:-1])
    def gate(self,a,s,r,ok,**updates):
        q=np.tile([.7,.1,.1,.1],(len(a),1))
        p=dict(enabled=True,activity=.6,class_conf=.5,slope=.2,shift_enabled=True,dwell=1);p.update(updates)
        return dynamic_decisions(np.array(a),q,np.array(s),np.array(r),np.array(ok),p)
    def test_dynamic_threshold(self):
        np.testing.assert_array_equal(self.gate([.7]*3,[0]*3,[0,.5,1],[True]*3),[1,1,-1])
    def test_gross_and_sparse_shift_abstain(self):
        np.testing.assert_array_equal(self.gate([.99,.99,.99],[0,1,-1],[0]*3,[True]*3,shift_enabled=False),[1,-1,-1])
    def test_confirmation_resets_after_invalid(self):
        np.testing.assert_array_equal(self.gate([.99]*4,[0]*4,[0]*4,[True,True,False,True,True],dwell=2),[-1,1,-1,-1,1])
    def test_dynamic_validation_grid(self):
        records=[]
        for g in range(5):
            y=np.r_[np.zeros(20,int),np.ones(20,int)] if g<3 else np.full(40,-1,int)
            a=np.r_[np.full(20,.1),np.full(20,.95)] if g<3 else np.full(40,.1)
            records.append(dict(ok=np.ones(40,bool),truth=y,group=g,a=a,q=np.tile([.8,.1,.05,.05],(40,1)),strata=np.zeros(40,int),severity=np.linspace(0,1,40)))
        p=choose_dynamic(records,slopes=(0,.1))
        self.assertTrue(p["enabled"]);self.assertLessEqual(p["calibration_worst_idle"],.05);self.assertLessEqual(p["calibration_worst_rest"],.005)
        self.assertEqual(p["calibration_correct_active"],[1,1,1]);self.assertFalse(p["shift_enabled"])
    def test_missing_group_rejected(self):
        with self.assertRaises(ValueError):
            choose_dynamic([dict(ok=np.ones(3,bool),truth=np.array([0,1,1]),group=0,a=np.array([.1,.9,.9]),q=np.tile([.7,.1,.1,.1],(3,1)),strata=np.zeros(3,int),severity=np.zeros(3))])
if __name__=="__main__":unittest.main()
