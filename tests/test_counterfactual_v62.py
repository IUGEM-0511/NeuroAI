import unittest
import numpy as np
from neuroai import counterfactual as cf, ocular_correction as oc
from neuroai.ocular_event_data import NAMES

class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(62);self.fs=250;self.t=np.arange(250)/250
    def make(self,n=40):
        e=self.rng.normal(0,.2,(n,2,250))
        e[:n//2,0]+=40*np.sin(2*np.pi*2*self.t)
        x=self.rng.normal(0,.5,(n,len(NAMES),250))+np.sin(2*np.pi*10*self.t)
        x[:,:5]+=oc.predictor(e,250)[:,:1]*.8
        return dict(x=x,e=e,opt=np.r_[np.ones(n//2,int),np.zeros(n-n//2,int)],group=np.arange(n))
    def test_exact_upper(self):
        self.assertAlmostEqual(cf.upper(0,29),1-.05**(1/29))
        self.assertEqual(cf.minimum_zero_errors(),29)
        self.assertLessEqual(cf.upper(0,cf.minimum_zero_errors(.1,.05/9),.05/9),.10)
    def test_zero_and_all_errors(self):
        self.assertEqual(cf.upper(0,0),1);self.assertEqual(cf.upper(7,7),1)
        with self.assertRaises(ValueError):cf.upper(2,1)
    def test_group_first_chronological(self):
        np.testing.assert_array_equal(cf.group_first(np.ones(5,bool),np.array([9,9,2,2,7])),[0,2,4])
    def test_group_failure_any_window(self):
        np.testing.assert_array_equal(cf.group_success(np.ones(4,bool),np.array([0,0,1,1]),np.array([1,0,1,1],bool)),[False,True])
    def test_covariance_shape(self):
        a=cf.covariance(self.make()["x"],250,(8,13))
        self.assertEqual(a.shape,(40,len(NAMES),len(NAMES)))
        np.testing.assert_allclose(np.trace(a,axis1=1,axis2=2),1,atol=1e-8)
    def test_group_insufficient_no_pseudoreplication(self):
        a=self.make();a["group"][:]=0
        m=cf.CalibrationLadder(250).fit(a,a,a,1)
        self.assertFalse(m.meta[1]["ready"]);self.assertEqual(m.meta[1]["counts"],[1]*5)
    def test_calibration_evidence(self):
        a,b,c=[self.make() for _ in range(3)]
        m=cf.CalibrationLadder(250).fit(a,b,c,1)
        self.assertEqual(m.meta[1]["chosen"],8,m.meta)
        self.assertTrue(m.meta[1]["ready"],m.meta)
    def test_independent_confirmation_rejects(self):
        a,b,c=[self.make() for _ in range(3)];c["x"]=self.rng.normal(0,1,c["x"].shape)
        m=cf.CalibrationLadder(250).fit(a,b,c,1)
        self.assertEqual(m.meta[1]["chosen"],8);self.assertFalse(m.meta[1]["ready"])
        self.assertEqual(len(m.meta[1]["ladder"]),1)
    def test_no_template_is_raw(self):
        r=self.make();m=cf.MotorProtection(NAMES,250)
        np.testing.assert_array_equal(m.protect(r["x"],r["x"]*.8,r["e"]),r["x"])
    def test_protects_both_hand_axes(self):
        r=self.make();x=r["x"];e=r["e"]
        m=cf.MotorProtection(NAMES,250);u=np.eye(len(NAMES))[:,[0,1]];m.axes={(8,13):u}
        d=np.zeros_like(x);d[:,0]=.1*np.sin(2*np.pi*10*self.t);d[:,1]=.15*np.sin(2*np.pi*11*self.t);d[:,2]=.2*np.sin(2*np.pi*2*self.t)
        z=m.protect(x,x-d,e)
        np.testing.assert_allclose(z[:,:2],x[:,:2],atol=1e-8)
        self.assertGreater(np.count_nonzero(z[:,2]!=x[:,2]),0)
    def test_unknown_optical_not_quiet(self):
        n=24;r=self.make(n);r.update(y=np.tile([0,1,2],8),trial=np.arange(n),opt=np.full(n,-1))
        m=cf.MotorProtection(NAMES,250).fit(r,True)
        self.assertFalse(m.axes);self.assertEqual(m.cutoff,0)
    def test_invalid_fallback(self):
        r=self.make();m=cf.MotorProtection(NAMES,250);m.axes={(8,13):np.eye(len(NAMES))[:,:1]}
        r["e"][0]=np.nan;z=m.protect(r["x"],r["x"]*.9,r["e"])
        np.testing.assert_array_equal(z[0],r["x"][0])
if __name__=="__main__":unittest.main()
