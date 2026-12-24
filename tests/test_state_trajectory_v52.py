import unittest
import numpy as np
from neuroai import state_trajectory as t,state_trajectory_data as d
from neuroai import paired_onset as o

def row(n=100,seed=52):
    rng=np.random.default_rng(seed)
    return dict(power=np.exp(rng.normal(1,.3,(n,12,15))),ok=np.ones(n,bool),tick=np.arange(n),
        y=(np.arange(n)//25)%4,trial=np.arange(n)//25,phase=np.zeros(n,int),person="subject",domain="test",date=0,run=1)

class StateTrajectory(unittest.TestCase):
    def setUp(self):
        self.r=row();self.p=t.profile({"eo":[row()],"ec":[row(seed=53)]})
    def test_state_profiles_distinct_and_missing_not_invented(self):
        r=row();r["ok"][:90]=False
        p=t.profile({"eo":[row()],"ec":[r]})
        self.assertEqual(set(p),{"eo"})
        self.assertTrue(np.isnan(t.features(row(),{})[0]).all())
        self.assertFalse(np.allclose(self.p["eo"]["center"],self.p["ec"]["center"]))
    def test_no_future_or_cue_information(self):
        a,s=t.features(self.r,self.p)
        self.r["power"][51:]*=100
        self.r.update(y=np.full(100,2),trial=np.arange(100),phase=np.ones(100))
        b,z=t.features(self.r,self.p)
        np.testing.assert_allclose(a[:51],b[:51],equal_nan=True)
        np.testing.assert_array_equal(s[:51],z[:51])
    def test_contiguity_and_quality_reset(self):
        self.r["ok"][10]=False;self.r["tick"][40:]+=1
        a,_=t.features(self.r,self.p)
        self.assertTrue(np.isnan(a[:8]).all())
        self.assertTrue(np.isnan(a[10:19]).all())
        self.assertTrue(np.isnan(a[40:48]).all())
        self.assertTrue(np.isfinite(a[48]).all())
    def test_previous_context_route(self):
        a,s=t.features(self.r,self.p)
        self.r["power"][40]*=500
        b,z=t.features(self.r,self.p)
        self.assertEqual(s[40],z[40])
        self.assertFalse(np.array_equal(a[40],b[40]))
    def test_static_pooled_and_state_same_eligibility(self):
        x=[t.features(self.r,self.p,k)[0] for k in ("static","pooled","state")]
        self.assertEqual([a.shape[1] for a in x],[18,54,54])
        for a in x[1:]:np.testing.assert_array_equal(np.isfinite(a).all(1),np.isfinite(x[0]).all(1))
    def test_physical_montage_missing_fcz(self):
        self.assertNotIn("FCz",d.CHANNELS)
        a,_=t.logpower(self.r)
        self.r["power"]=self.r["power"][...,t.IDX]
        b,_=t.logpower(self.r)
        np.testing.assert_allclose(a,b)
    def test_independent_heads_fit_and_fail_closed(self):
        w=t.Witness([self.r],{"subject":self.p},"state")
        self.assertEqual(set(w.heads),{1,2})
        a,_=w.score(self.r,self.p);self.assertTrue(np.isfinite(a[8:]).all())
        self.r["y"][:]=1
        w=t.Witness([self.r],{"subject":self.p},"state")
        self.assertFalse(w.heads)
        self.assertFalse(t.commands(self.r,w.score(self.r,self.p)[0]).any())
    def test_conflict_gap_and_veto(self):
        r=row(8);r["tick"][6:]+=1
        p=np.array([[.8,.2],[.8,.2],[.8,.8],[.2,.8],[.2,.8],[np.nan,.8],[.2,.8],[.2,.8]])
        z=t.commands(r,p)
        np.testing.assert_array_equal(z,[0,1,0,0,2,0,0,2])
        base=np.array([0,2,0,0,2,0,0,0])
        np.testing.assert_array_equal(t.veto(r,p,base),[0,0,0,0,2,0,0,0])
    def test_alternating_segments(self):
        e=[dict(onset=i*60,value="S 20" if i%2 else "S 21") for i in range(8)]
        z=d.segments("rest",e,480000)
        self.assertEqual(len(z),8);self.assertEqual(z[0],(1000,59000,0,0))
        e.append(dict(onset=3,value="boundary"))
        with self.assertRaises(ValueError):d.segments("rest",e,480000)
    def test_splits_nonoverlap(self):
        a=o.interval(row(300),0,20);b=o.interval(row(300),20,50)
        self.assertGreaterEqual(b["tick"][0]-a["tick"][-1],4)
        self.assertFalse(set(d.IOWA)&set(range(101,126)))

if __name__=="__main__":unittest.main()
