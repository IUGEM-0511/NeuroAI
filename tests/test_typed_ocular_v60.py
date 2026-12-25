import unittest
import numpy as np
from neuroai import ocular_events as ev, typed_ocular as to, typed_ocular_benchmark as bench
from neuroai import typed_optical_labels as op, identifiable_ocular as io
from neuroai.ocular_event_data import NAMES

class TypedTests(unittest.TestCase):
    def test_clock_hold_and_outlier(self):
        u=np.arange(40)*8.+10_000;v=(u-10_000)*1.0001+4
        p,m=ev.clock(u,v)
        np.testing.assert_allclose(np.polyval(p,u),v,atol=1e-8)
        self.assertLess(m["held_anchor_max_ms"],.001)
        v[15]+=.4
        with self.assertRaises(ValueError):ev.clock(u,v)
    def test_optical_categories_and_loss(self):
        t=np.arange(900)/300;g=np.zeros((900,2,2));valid=np.ones((900,2),bool)
        lost=(t>=.4)&(t<.55);valid[lost]=False
        sac=np.where((t>=1.4)&(t<1.45),1,np.where((t>=2.4)&(t<2.45),2,np.nan))
        g[t>=1.45,:,0]=50;g[t>=2.45,:,1]=60
        e=ev.extract(t,g,valid,sac,lost)
        self.assertEqual([v.kind for v in e],[1,2,3])
        y,mask,n=ev.windows(np.array([0,1000,2000]),1000,t,valid.all(1),e,[0,3])
        np.testing.assert_array_equal(y,[1,2,3]);self.assertTrue(np.all(mask[:,0]==0));self.assertTrue(np.all(mask[:,-1]==0))
        y,_,_=ev.windows(np.array([0,1000,2000]),1000,t,valid.all(1),e,[.01,2.99])
        np.testing.assert_array_equal(y,[-1,2,-1])
    def test_mixed_or_unknown_not_clean(self):
        t=np.arange(600)/300;valid=np.ones(600,bool)
        y,m,_=ev.windows([0,1000],1000,t,valid,[ev.Event(1,.2,.3),ev.Event(2,.5,.55),ev.Event(-1,1.5,1.6)],[0,2])
        np.testing.assert_array_equal(y,[-1,-1]);self.assertFalse(m.any())
    def test_peak_pairs_unique(self):
        e=[ev.Event(1,.9,1.1),ev.Event(1,1.02,1.12),ev.Event(2,3,3.1)]
        a=ev.match_peaks(e,[1.05,3.05])
        self.assertEqual(a["matched"],1);self.assertEqual(a["optical_proxies"],2)
    def test_independent_type_fit_and_unknown(self):
        rng=np.random.default_rng(60)
        y=np.repeat(np.arange(4),24)
        def features():return np.eye(4)[y]*5+rng.normal(0,.05,(len(y),4))
        m=to.TypeConfidence().fit(*[(features(),y) for _ in range(3)])
        p,_=m.choose(features());self.assertTrue(all(v["ready"] for v in m.metadata.values()))
        np.testing.assert_array_equal(p,y)
        p,_=m.choose(np.full((1,4),np.nan));self.assertEqual(p[0],0)
        a=np.ones((len(y),4));m.fit((a,y),(a,y),(a,y));self.assertFalse(any(v["ready"] for v in m.metadata.values()))
    def test_conflicting_types_abstain(self):
        class M:
            threshold=.6
            def score(self,f):return np.full(len(f),.9)
        m=to.TypeConfidence();m.models={k:M() for k in to.TYPES};m.metadata={k:{"ready":True} for k in to.TYPES}
        p,_=m.choose(np.zeros((3,2)));self.assertFalse(p.any())
    def row(self,n=48,unknown=False):
        rng=np.random.default_rng(606);t=np.arange(250)/250
        opt=np.tile([0,1],n//2);e=rng.normal(0,.4,(n,1,250))
        e+=np.where(opt[:,None,None]==1,45.,.8)*np.sin(2*np.pi*2*t+rng.uniform(0,6,(n,1,1)))
        x=rng.normal(0,.8,(n,len(NAMES),250))+3*np.sin(2*np.pi*10*t)
        x[:,:8]+=.8*e
        return dict(x=x,e=e,y=np.zeros(n,int),opt=np.full(n,-1) if unknown else opt,mask=np.ones((n,250)))
    def test_inadequate_history_raw(self):
        r=self.row(16,True);m=to.TypedOcular(NAMES,250).fit(r,r,r)
        arms,_,s=m.apply(r)
        self.assertFalse(any(v["ready"] for v in m.conf.metadata.values()))
        for z in arms.values():np.testing.assert_array_equal(z,r["x"])
        self.assertFalse(s["typed_joint_active"].any())
    def test_spatial_gain_and_bound(self):
        r=self.row();m=to.Transfer(250,NAMES).fit(r,r,r,1)
        self.assertTrue(m.meta["ready"]);self.assertGreater(np.count_nonzero(m.gains),0)
        self.assertLess(np.count_nonzero(m.gains),len(NAMES));self.assertLessEqual(m.gains.max(),.75)
        d=m.delta(r["x"],r["e"],r["mask"])
        self.assertGreater(np.linalg.norm(d),0)
        model=to.TypedOcular(NAMES,250);d,s=io.bounded(r["x"],d,250,model.lap,model.basis)
        for k,cap in zip(io.KEYS,(.10,.075,.10,.075,.25)):self.assertLessEqual(s[k].max(),cap+1e-9)
    def test_risk_cannot_swap_false_windows(self):
        r=dict(y=np.array([0,0,1,1,1,1]),trial=np.array([0,1,2,2,2,2]),kind=np.array(["rest","rest","hand","hand","hand","hand"]),valid=np.ones(6,bool))
        raw=np.array([[.1,.8,.1],[.8,.1,.1]]+[[.7,.2,.1]]*4)
        cand=np.array([[.8,.1,.1],[.1,.8,.1]]+[[.1,.8,.1]]*4)
        a=bench.compare(r,raw,cand);self.assertEqual(a["new_false_windows"],1);self.assertFalse(a["pass_risk"])
    def test_eyelink_labels_and_separated_support(self):
        rows=[dict(onset="1.0",duration=".1",trial_type="blink"),
              dict(onset="2.0",duration=".04",trial_type="saccade",sacc_endx="80",gaze_x="0",sacc_endy="5",gaze_y="0"),
              dict(onset="3.0",duration=".04",trial_type="saccade",sacc_endx="0",gaze_x="0",sacc_endy="80",gaze_y="0"),
              dict(onset="4",duration=".7",trial_type="fixation")]
        a,b=op.label_events(rows)
        self.assertEqual([v[2] for v in a],[1,2,3])
        self.assertEqual([v[1] for v in op.event_windows(a,b,np.ones(3000),0,500,3000)],[1,2,3,0])
if __name__=="__main__":unittest.main()
