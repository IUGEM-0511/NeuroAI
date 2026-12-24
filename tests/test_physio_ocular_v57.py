import unittest
import numpy as np
from neuroai import physio_ocular as po, ocular_correction as oc

class PhysioTests(unittest.TestCase):
    def fixture(self,channels=3,fs=250):
        t=np.arange(fs)/fs;rng=np.random.default_rng(23)
        e=np.stack([np.stack([(18+3*j)*np.sin(2*np.pi*(j+1)*t+rng.uniform(0,6)) for j in range(channels)]) for _ in range(30)])
        clean=np.stack([3*np.sin(2*np.pi*10*t),4*np.sin(2*np.pi*20*t),5*np.cos(2*np.pi*12*t)])
        x=clean[None]+e[:,:1]*np.array([.8,.5,-.3])[None,:,None]
        return x,e
    def test_profile_and_caps_native_and_car(self):
        for channels,fs in ((3,250),(1,1000)):
            x,e=self.fixture(channels,fs)
            for car in (False,True):
                m=po.AdaptiveOcular.fit_regression(x,e,fs,car).calibrate(e*.1,e)
                a,b,q,z=m.apply(x,e)
                self.assertTrue(q.all());self.assertTrue((z["subtracted"]<=.25+1e-10).all())
                self.assertTrue((z["gain"]>0).any())
                self.assertTrue((po.band_delta(x,x-b,fs,8,13,car)<=po.MU_CAP+1e-9).all())
                self.assertTrue((po.band_delta(x,x-b,fs,13,30,car)<=po.BETA_CAP+1e-9).all())
    def test_low_eog_fallback_and_high_signal(self):
        x,e=self.fixture();m=po.AdaptiveOcular.fit_regression(x,e).calibrate(e*.1,e)
        a,b,q,z=m.apply(x,e*.001)
        np.testing.assert_array_equal(x,b);self.assertTrue((z["gain"]==0).all())
        a,b,q,z=m.apply(x,e)
        self.assertGreater(z["gain"].mean(),0)
    def test_negative_agreement_and_missing(self):
        x,e=self.fixture();m=po.AdaptiveOcular.fit_regression(x,e).calibrate(e*.1,e)
        a,b,q,z=m.apply(-x,e)
        np.testing.assert_allclose(b,-x)
        e[0,0,0]=np.nan;a,b,q,z=m.apply(x,e)
        self.assertFalse(q[0]);np.testing.assert_array_equal(b[0],x[0])
    def test_reference_required(self):
        x,e=self.fixture();m=po.AdaptiveOcular.fit_regression(x,e)
        a,b,q,z=m.apply(x,e);self.assertFalse(q.any());np.testing.assert_array_equal(b,x)
    def test_no_future_window_dependency(self):
        x,e=self.fixture();m=po.AdaptiveOcular.fit_regression(x,e).calibrate(e*.1,e)
        a,b,q,z=m.apply(x,e);x[-1]*=4;e[-1]*=5;_,d,_,_=m.apply(x,e)
        np.testing.assert_array_equal(d[:-1],b[:-1])
    def test_gate_recovers_quality_dependent_expert(self):
        n=240;y=np.tile([0,1,2],80);truth=np.stack([y==1,y==2],1)
        good=.1+.8*truth;bad=1-good;load=np.repeat([0.,1.],120)
        a=np.where(load[:,None]==0,good,bad);b=np.where(load[:,None]==0,bad,good)
        row=dict(raw_power=np.ones((n,12,3)),load=load,y=y,tick=np.arange(n)*4)
        gate=po.RhythmSelector().fit([(row,a,b)]);w=gate.route(row)
        self.assertGreater(w[:120].mean(),w[120:].mean())
        self.assertLess(np.mean((gate.score(row,a,b)-truth)**2),np.mean((.5*a+.5*b-truth)**2))
        snapshot=gate.metadata();row["y"][:]=2;np.testing.assert_array_equal(gate.route(row),w);self.assertEqual(gate.metadata(),snapshot)
    def test_sparse_gate_fallback(self):
        gate=po.RhythmSelector();row=dict(raw_power=np.ones((5,12,3)),load=np.full(5,np.nan))
        np.testing.assert_array_equal(gate.route(row),np.full(5,.5))
    def test_invalid_montage(self):
        x,e=self.fixture();m=po.AdaptiveOcular.fit_regression(x,e).calibrate(e*.1,e)
        with self.assertRaises(ValueError):m.apply(x,e[:,:1])
if __name__=="__main__":unittest.main()
