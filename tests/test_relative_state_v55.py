import unittest
import numpy as np
from neuroai import relative_state as r,relative_state_data as data,delayed_intent as old

def fixture(state,session=1,seed=55,n=160):
    rng=np.random.default_rng(seed+session)
    x=rng.normal(0,.15,(n,8));e=rng.normal(0,.15,(n,9))
    x[:,0]+=(-4,4,-4)[state];x[:,1]+=(-4,-4,5)[state]
    e[:,0]+=5 if state==2 else -5
    return dict(state=r.STATES[state],session=session,ctx_abs=x.copy(),ctx_rel=x,eye=e,
        tick=np.arange(n),ok=np.ones(n,bool),y=np.zeros(n,int),phase=np.ones(n,int),
        trial=np.arange(n)//20,person="fixture",domain="fixture",date=session,run=state)

class Relative(unittest.TestCase):
    def setUp(self):
        self.ref=[fixture(k,s,50) for s in (1,2) for k in range(3)]
        self.cal=[fixture(k,s,70) for s in (1,2,3) for k in range(3)]
        self.model=r.Context(self.ref,self.cal)
        self.eye=r.EyeArtifact(self.ref,self.cal)
    def test_per_channel_gain_invariance(self):
        rng=np.random.default_rng(1);p=np.exp(rng.normal(size=(22,12,4)));g=np.array([.1,3,9,20])
        np.testing.assert_allclose(r.spectral_context(p),r.spectral_context(p*g),atol=1e-12)
        self.assertFalse(np.allclose(r.spectral_context(p,False),r.spectral_context(p*g,False)))
    def test_zero_and_nan_invalid(self):
        p=np.ones((3,12,4));p[1]=0;p[2,0,0]=np.nan
        q=r.spectral_context(p);self.assertTrue(np.isfinite(q[0]).all());self.assertTrue(np.isnan(q[1:]).all())
    def test_robust_temp_from_historical_groups(self):
        self.assertTrue(self.model.available);self.assertEqual(self.model.sessions,[1,2]);self.assertTrue(all(x in r.TEMPS for x in self.model.temps))
        self.assertTrue(np.all((self.model.weights>=.25)&(self.model.weights<=1)))
        for k in range(3):
            a=self.model.probability(fixture(k,4));np.testing.assert_allclose(a.sum(1),1)
            self.assertGreater((a.argmax(1)==k).mean(),.95)
    def test_unseen_missing_class_fail_closed(self):
        v=r.Context(self.ref[:-1],self.cal);self.assertTrue(v.available)
        v=r.Context([a for a in self.ref if a["state"]!="unknown"],self.cal)
        self.assertFalse(v.available);self.assertTrue((v.route(fixture(0))==-1).all())
    def test_no_future_or_current_route(self):
        a=fixture(0,4);p=self.model.route(a);a["ctx_rel"][80:]=1e3
        np.testing.assert_array_equal(p[:81],self.model.route(a)[:81])
    def test_gap_resets_context(self):
        a=fixture(0,4);p=self.model.route(a);self.assertTrue((p[:8]==-1).all());self.assertTrue((p[8:]==0).any())
        a["tick"][60:]+=4;self.assertTrue((self.model.route(a)[60:68]==-1).all())
    def test_eye_never_direction_or_state_feature(self):
        a=fixture(0,4);p=self.model.probability(a);v=self.eye.score(a);a["eye"][:]=100
        np.testing.assert_array_equal(p,self.model.probability(a));self.assertFalse(np.allclose(v,self.eye.score(a)))
        a["ctx_rel"][:]=1e3;self.assertTrue(np.isfinite(self.eye.score(a)).all())
    def test_eye_missing_and_quality(self):
        t=np.arange(1000)/250;x=np.stack([30*np.sin(2*np.pi*2*t+i) for i in range(3)])
        q=data.eye_features(x,250,[0,250,500]);self.assertEqual(q.shape,(3,9));self.assertTrue(np.isfinite(q).all())
        x[:,250:500]=np.nan;self.assertTrue(np.isnan(data.eye_features(x,250,[250])).all())
    def test_prefix_no_restart_or_flip(self):
        a=fixture(0,n=20);base=np.array([0]+[1]*9+[0]+[2]*9);prob=np.zeros(20);prob[5]=1
        z=r.prefix_veto(a,base,prob,.85);self.assertTrue(np.all((z==0)|(z==base)));self.assertTrue((z[5:10]==0).all());self.assertTrue((z[11:]==2).all())
        np.testing.assert_array_equal(r.prefix_veto(a,base,prob,None),base)
    def test_veto_historical_gain_and_loss(self):
        a=fixture(0,n=80);a["y"][20:40]=1;a["y"][40:60]=2
        base=np.zeros(80,int);base[22:27]=1;base[42:47]=2;base[62:67]=1
        p=np.zeros(80);p[62:67]=1
        th,z=r.select_gate([a],[base],[p],r.VETO_GRID);self.assertIsNotNone(th)
        p[22:27]=1;th,z=r.select_gate([a],[base],[p],r.VETO_GRID);self.assertIsNone(th)
    def test_veto_missing_eog_preserves_no_new_policy(self):
        a=fixture(0,n=80);base=np.ones(80,int);p=np.full(80,np.nan)
        self.assertTrue((r.prefix_veto(a,base,p,.85)==0).all())
        np.testing.assert_array_equal(r.prefix_veto(a,base,p,None),base)
    def test_bipolar_native_power_gain_shape(self):
        t=np.arange(500)/250;x=np.stack([10*np.sin(2*np.pi*freq*t) for freq in (9,13,20)])
        a=data.native_power(x,250,[0,250]);self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a.shape,(2,12,3))
if __name__=="__main__":unittest.main()
