import unittest
import numpy as np
from neuroai.cessation_validation import estimate,residualize,features
from neuroai.stop_ignore_validation import partial_offset,eeg_features

class CessationTests(unittest.TestCase):
    def test_quiet_no_motion_is_not_stop(self):
        rng=np.random.default_rng(1);w={k:rng.normal(size=4000) for k in ("FDI","Goni","Pres")}
        w["sampleRate"]=1000
        # Exact constant sensors have no evidence of a movement-to-rest event.
        w["Goni"][:]=0;w["Pres"][:]=0
        self.assertIsNone(estimate(w,2))
    def test_multimodal_synthetic_stop(self):
        rng=np.random.default_rng(2);n=4000;t=np.arange(n)/1000
        mask=(t<2.3)
        w={"sampleRate":1000,"FDI":rng.normal(size=n)*(1+10*mask),
           "Goni":np.sin(2*np.pi*5*np.minimum(t,2.3))*50+rng.normal(size=n)*.1,
           "Pres":np.sin(2*np.pi*5*np.minimum(t,2.3))*80+rng.normal(size=n)*.1}
        p=estimate(w,2);self.assertIsNotNone(p);self.assertGreaterEqual(p[0],2.2);self.assertLess(p[0],2.45)
    def test_no_time_in_residual(self):
        rng=np.random.default_rng(3);y=np.r_[np.zeros(10),np.ones(10)]
        x={"central":rng.normal(size=(20,3)),"motion":rng.normal(size=(20,4)),"time":rng.normal(size=(20,3))}
        z={k:v.copy() for k,v in x.items()}
        a,b=residualize(x,z,y);z["time"]+=10000;x["time"]-=10000;c,d=residualize(x,z,y)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
    def test_partial_burst_not_no_activity(self):
        self.assertIsNone(partial_offset(np.zeros(200),np.ones(100)))
    def test_partial_burst_offset(self):
        rng=np.random.default_rng(3);a=rng.normal(size=100);x=rng.normal(size=200)
        x[20:70]*=30
        result=partial_offset(x,a);self.assertIsNotNone(result);self.assertGreaterEqual(result,140)
    def test_features_finite_short_window(self):
        rng=np.random.default_rng(3);a=eeg_features(rng.normal(size=(50,5)),rng.normal(size=(100,5)))
        self.assertTrue(np.isfinite(a).all())
if __name__=="__main__":unittest.main()
