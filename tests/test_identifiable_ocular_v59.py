import unittest
import numpy as np
from neuroai import identifiable_ocular as io, identifiable_blink as ib, ocular_correction as oc, physio_ocular as po, spatial_ocular as so
from neuroai.cognitive_safety_data import BNCI_CHANNELS
class IdentifiableTests(unittest.TestCase):
    def setUp(self):
        self.fs=250;self.names=BNCI_CHANNELS;self.rng=np.random.default_rng(59)
    def blocks(self,n,artifact):
        t=np.arange(self.fs)/self.fs
        e=self.rng.normal(0,.5,(n,3,self.fs))
        e+=((35 if artifact else 1)*np.sin(2*np.pi*2*t+self.rng.uniform(0,6,(n,3,1))))
        x=self.rng.normal(0,.8,(n,len(self.names),self.fs))+3*np.sin(2*np.pi*10*t)
        x[:,:12]+=.7*e[:,0:1];return x,e
    def fit(self,n=32):
        return io.IdentifiableOcular(self.names,self.fs).fit(self.blocks(n,True),self.blocks(n,False),self.blocks(28,True),self.blocks(28,False),self.blocks(28,True),self.blocks(28,False))
    def test_insufficient_fit_is_exact_raw(self):
        model=self.fit(4);x,e=self.blocks(12,True)
        arms,q,s=model.apply(x,e)
        self.assertFalse(model.meta["ready"]);self.assertFalse(s["active"].any())
        np.testing.assert_array_equal(arms["identifiable"],x)
    def test_independent_confirmation_and_spatial_gains(self):
        m=self.fit();self.assertTrue(m.meta["ready"]);self.assertTrue(m.meta["confirmation"]["pass"])
        self.assertGreater(np.count_nonzero(m.gains),0);self.assertLess(np.count_nonzero(m.gains),len(self.names))
        self.assertLessEqual(m.gains.max(),.75)
    def test_nullspace_and_bounds(self):
        x,e=self.blocks(10,True);d=self.rng.normal(0,5,x.shape);basis=io.rhythm_basis(self.fs)
        z=d-(d@basis)@basis.T
        # The constant is removed as in actual band_delta.
        np.testing.assert_allclose(oc.center(z)@basis,0,atol=2e-12)
        delta,s=io.bounded(x,d,self.fs,so.laplacian(self.names),basis)
        for a,c in zip(io.KEYS,(.10,.075,.10,.075,.25)):self.assertTrue(np.all(s[a]<=c+1e-9))
        self.assertGreater(np.linalg.norm(delta),0)
    def test_actual_correction_bound(self):
        model=self.fit();x,e=self.blocks(18,True);a,q,s=model.apply(x,e)
        self.assertTrue(s["active"].any())
        d=x-a["identifiable"];l=so.laplacian(self.names)
        for lo,hi,cap in ((8,13,.10),(13,30,.075)):
            self.assertLessEqual(po.band_delta(x,d,self.fs,lo,hi,True).max(),cap+1e-9)
            self.assertLessEqual(po.band_delta(np.einsum("lc,nct->nlt",l,x),np.einsum("lc,nct->nlt",l,d),self.fs,lo,hi,False).max(),cap+1e-9)
    def test_bad_eog_raw_fallback(self):
        m=self.fit();x,e=self.blocks(3,True);e[0,0,0]=np.nan;e[1]=0;e[2]*=1000
        a,q,s=m.apply(x,e);self.assertFalse(q.any());np.testing.assert_array_equal(a["identifiable"],x)
    def test_confidence_threshold_refuses_no_separation(self):
        x=np.ones((20,2));y=np.r_[np.zeros(10,int),np.ones(10,int)]
        c=io.EyeConfidence().fit(x,y).tune(x,y);self.assertIsNone(c.threshold);self.assertIsNone(c.confirm(x,y))
    def test_optical_label_clock_and_guard(self):
        pupil=np.ones(5*500);pupil[1100:1200]=0
        y=ib.labels(np.arange(5)*500,500,[(2.2,.2)],pupil,0)
        np.testing.assert_array_equal(y,[0,-1,1,0,0])
        y=ib.labels(np.arange(5)*500,500,[(2.2,.2)],pupil,1.001)
        self.assertEqual(y[0],-1)
    def test_no_optical_labels_as_features(self):
        _,e=self.blocks(8,True);f=io.eye_features(e,self.fs);self.assertEqual(f.shape,(8,12))
if __name__=="__main__":unittest.main()
