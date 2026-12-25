import unittest
import numpy as np
from neuroai import source_demix as dm, source_demix_data as data, ocular_correction as oc
from neuroai.ocular_event_data import NAMES

class DemixTests(unittest.TestCase):
    def setUp(self):
        self.fs=250;self.rng=np.random.default_rng(61)
    def make(self,n=24,delay=5,weak=False):
        fs=self.fs;time=np.arange(fs)/fs;labels=np.repeat([0,2],n)
        z=np.zeros((2*n,fs))
        for i in range(n,2*n):
            z[i]=dm.ocular_trace(fs,.30+self.rng.uniform(-.07,.07),.55,2,100*self.rng.choice([-1,1]))
        u=oc.predictor(z[:,None],fs)[:,0]
        e=self.rng.normal(0,.4,(2*n,2,fs));e[:,0]+=40*u
        e[:,1]+=self.rng.normal(0,1,(2*n,fs))
        # Matched quiet calibration distribution across disjoint synthetic draws.
        e[:n,0]=np.linspace(.25,.8,n)[:,None]*np.sin(2*np.pi*2*time)
        x=self.rng.normal(0,.7,(2*n,len(NAMES),fs))+3*np.sin(2*np.pi*10*time+self.rng.uniform(0,6,(2*n,len(NAMES),1)))
        x[:,:6]+=dm.shift(40*u,delay)[:,None,:]*1.2
        if weak:
            z[n:]=self.rng.normal(0,.4,z[n:].shape)
        return dict(x=x,e=e,opt=labels,trace=z)
    def test_shift_no_wrap(self):
        x=np.arange(5)
        np.testing.assert_array_equal(dm.shift(x,2),[0,0,0,1,2])
        np.testing.assert_array_equal(dm.shift(x,-2),[2,3,4,0,0])
        np.testing.assert_array_equal(dm.shift(x,9),np.zeros(5))
    def test_signed_traces_and_bad_interval(self):
        a=dm.ocular_trace(250,.2,.3,2,100);b=dm.ocular_trace(250,.2,.3,2,-100)
        np.testing.assert_allclose(a,-b)
        self.assertFalse(dm.ocular_trace(250,-.2,.3,1).any())
    def test_joint_independent_validation_and_bounds(self):
        r=[self.make() for _ in range(4)]
        m=dm.TemporalTemplate(NAMES,250,2).fit(*r[:3])
        self.assertTrue(m.meta["ready"],m.meta)
        self.assertGreater(np.count_nonzero(m.weight),0)
        self.assertEqual(m.meta["source"],0)
        z,s=m.apply(r[3]);q=r[3]["opt"]==2
        self.assertTrue(s["active"][q].any())
        self.assertFalse(s["active"][~q].any())
        np.testing.assert_array_equal(z[~q],r[3]["x"][~q])
        for k,cap in zip(dm.io.KEYS,dm.CAPS):self.assertLessEqual(s[k].max(),cap+1e-9)
    def test_weak_instrument_abstains(self):
        r=[self.make(weak=True) for _ in range(4)]
        m=dm.TemporalTemplate(NAMES,250,2).fit(*r[:3])
        self.assertFalse(m.meta["ready"])
        z,s=m.apply(r[3]);np.testing.assert_array_equal(z,r[3]["x"]);self.assertFalse(s["active"].any())
    def test_optical_mismatch_current_reverts(self):
        r=[self.make() for _ in range(4)]
        m=dm.TemporalTemplate(NAMES,250,2).fit(*r[:3])
        self.assertTrue(m.meta["ready"],m.meta)
        h=r[3];h["trace"]=-h["trace"];out,s=m.apply(h)
        np.testing.assert_array_equal(out,h["x"]);self.assertFalse(s["active"].any())
    def test_insufficient_data(self):
        r=self.make(6);m=dm.TemporalTemplate(NAMES,250,2).fit(r,r,r)
        self.assertEqual(m.meta["reason"],"insufficient historical events")
        z,_=m.apply(r);np.testing.assert_array_equal(z,r["x"])
    def test_physical_type_unknown_not_instrument(self):
        r=[self.make() for _ in range(4)]
        m=dm.PersonalDemix(NAMES,250).fit(*r[:3],kinds=(2,))
        # Known optical label required for joint; physical-only can be tested
        # when one separately confirmed mixed calibration model is defined.
        h=dict(r[3],opt=np.full(len(r[3]["opt"]),-1))
        z,s=m.apply(h,"joint");np.testing.assert_array_equal(z,h["x"])
        self.assertFalse(s["active"].any())
    def test_optical_clock_support_and_conflict(self):
        t=np.arange(1000)/500;v=np.ones(len(t),bool)
        e=[data.Evidence(.44,.55,2,-80)]
        k,z=data.label_window(0,250,t,v,e,(0,2))
        self.assertEqual(k,2);self.assertLess(z[-1],0)
        self.assertEqual(data.label_window(0,250,t,v,e,(.01,2))[0],-1)
        self.assertEqual(data.label_window(0,250,t,v,e+[data.Evidence(.65,.70,3,50)],(0,2))[0],-1)
    def test_event_windows_never_overlap_or_enter_task(self):
        t=np.arange(2500)/500;v=np.ones(len(t),bool);e=[data.Evidence(1.4,1.5,2,60),data.Evidence(3.4,3.5,2,-60)]
        z=data.allocate_events(t,v,e,(0,5),250,lambda a,b:a>=.9 and b<=3)
        self.assertTrue(all(a>=.9 and a+1<=3 for a,k,tr in z))
        self.assertTrue(all(z[i+1][0]>=z[i][0]+1 for i in range(len(z)-1)))
        self.assertTrue(any(k==2 for a,k,tr in z))
    def test_invalid_eog_fallback(self):
        r=[self.make() for _ in range(4)]
        m=dm.TemporalTemplate(NAMES,250,2).fit(*r[:3])
        h=r[3];h["e"][24:]=np.nan
        z,s=m.apply(h);np.testing.assert_array_equal(z,h["x"]);self.assertFalse(s["active"].any())

if __name__=="__main__":unittest.main()
