import unittest
import numpy as np
from neuroai import ocular_correction as oc
from neuroai import ocular_correction_benchmark as bench

class TestOcularCorrection(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(9);t=np.arange(250)/250
        e=np.stack([np.stack([50*np.sin(2*np.pi*(1+j)*t+rng.uniform(0,6)) for j in range(3)]) for _ in range(30)])
        clean=np.broadcast_to(np.stack([4*np.sin(2*np.pi*10*t),4*np.sin(2*np.pi*20*t),3*np.cos(2*np.pi*12*t)]),(30,3,250)).copy()
        x=clean+.6*e
        return x,e,clean
    def test_regression_decreases_error_and_caps_energy(self):
        x,e,c=self.fixture();reg=oc.OcularRegression().fit(x[:20],e[:20]);z,q,f=reg.correct(x[20:],e[20:])
        self.assertTrue(q.all());self.assertTrue(np.all(f<=.250000001))
        self.assertLess(np.mean((z-c[20:])**2),np.mean((x[20:]-c[20:])**2))
        self.assertEqual(reg.n,20)
    def test_invalid_and_unavailable(self):
        x,e,c=self.fixture();m=oc.OcularRegression().fit(x[:4],e[:4])
        z,q,f=m.correct(x,e);np.testing.assert_array_equal(z,x);self.assertFalse(q.any())
        m.fit(x,e);e[0,0,0]=np.nan;z,q,f=m.correct(x,e)
        self.assertFalse(q[0]);np.testing.assert_array_equal(z[0],x[0]);self.assertTrue(np.isnan(f[0]))
    def test_causal_predictor(self):
        x,e,c=self.fixture();a=oc.predictor(e,250);e[:,:,120:]+=500
        # Window centering depends on all samples *within* the observed window,
        # never another window or a future recording. Different later windows
        # must not change earlier outputs.
        x,e,c=self.fixture();m=oc.OcularRegression().fit(x[:20],e[:20])
        a=m.correct(x,e)[0];x[-1]*=3;e[-1]*=2;b=m.correct(x,e)[0]
        np.testing.assert_array_equal(a[:-1],b[:-1])
    def test_clean_rhythm_retention(self):
        x,e,c=self.fixture();m=oc.OcularRegression().fit(x,e)
        e*=.001;z,q,_=m.correct(c,e)
        self.assertLess(np.mean((z-c)**2),.1)
    def test_power_matched_constant_shape(self):
        x,e,c=self.fixture();p=oc.power(x,250);self.assertEqual(p.shape,(30,12,3));self.assertTrue(np.isfinite(p).all())
    def test_no_direction_flip_or_restart(self):
        row=dict(tick=np.arange(8),ok=np.ones(8,bool));parent=np.array([0,1,1,1,1,1,0,0]);base=np.array([0,1,0,0,0,0,0,0])
        p=np.tile([.9,.1],(8,1));q=np.ones(8,bool);q[3]=False
        self.assertEqual(oc.recover(row,parent,base,p,p,q,.6).tolist(),[0,1,1,0,0,0,0,0])
        np.testing.assert_array_equal(oc.recover(row,parent,base,p,p[:,::-1],q,.6),base)
        np.testing.assert_array_equal(oc.recover(row,parent,base,p,p,q,None),base)
    def test_missing_eog(self):
        row=dict(tick=np.arange(6),ok=np.ones(6,bool));parent=np.array([0,2,2,2,2,0]);base=np.array([0,2,0,0,0,0]);p=np.tile([.1,.9],(6,1))
        np.testing.assert_array_equal(oc.recover(row,parent,base,p,p,np.zeros(6,bool),.6),base)
    def test_joint_unknown(self):
        class Model:
            def __init__(self,p):self.p=np.array(p)
            def route(self,r):return self.p
        m=bench.JointContext(Model([0,1,-1,0]),Model([0,0,1,-1]));self.assertEqual(m.route({}).tolist(),[0,-1,-1,-1])

if __name__=="__main__":unittest.main()
