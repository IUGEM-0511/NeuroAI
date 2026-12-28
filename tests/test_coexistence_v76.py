import unittest
import numpy as np
from neuroai import coexistence as co,coexistence_benchmark as cb,coexistence_data as cd

def fixture(people=(1,2,3),seed=76):
    rng=np.random.default_rng(seed);rows=[]
    for p in people:
        for d in (1,2):
            for k,state in enumerate(co.STATES):
                for t in (1,2):
                    for i in range(8):rows.append((p,d,state,t,i+(t-1)*8,k))
    n=len(rows);p,d,s,t,j,k=map(np.asarray,zip(*rows));k=k.astype(int);p=p.astype(int);d=d.astype(int);t=t.astype(int);j=j.astype(int)
    x=rng.normal(0,.3,(n,7,5));x[:,:3,1]+=(k!=0)[:,None]*.8;x[:,3:,1]+=(k!=1)[:,None]*.5
    return dict(power=x,reference=rng.normal(0,.1,x.shape),task=s,y=(k!=0).astype(int),person=p,session=d,target=t,trial=j,phase=np.zeros(n,int),record=np.array([f"{a}-{b}-{c}" for a,b,c in zip(p,d,s)]),domain=np.full(n,"forenzo"),slot=j/16,run=np.zeros(n,int))

class TestCoexistence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=fixture();cls.cal=fixture((4,5),77);cls.held=fixture((6,7,8),78)
        cls.h=co.Motor("specific",1.).fit(cls.fit);cls.g=co.StateSupport().fit(cls.fit)
        assert cls.g.calibrate(cls.cal)
    def test_group_split(self):
        self.assertFalse(set(cd.FIT)&set(cd.CAL));self.assertFalse(set(cd.HELD)&set(cd.CAL));self.assertFalse(set(cd.FIT)&set(cd.HELD))
    def test_weights(self):
        x=co.features(self.fit,"specific");y,w,g=co.balanced(self.fit,x)
        self.assertAlmostEqual(w.sum(),1)
        for c in range(3):self.assertAlmostEqual(w[y==c].sum(),1/3)
        for p in (1,2,3):self.assertAlmostEqual(w[self.fit["person"]==p].sum(),1/3)
        self.assertEqual(len(g),12)
    def test_motor_inference_no_metadata(self):
        a=self.h.score(self.held);b=self.h.score({"power":self.held["power"]})
        np.testing.assert_array_equal(a,b);self.assertGreater(np.mean(a[self.held["y"]==1]),np.mean(a[self.held["y"]==0]))
    def test_state_no_metadata(self):
        np.testing.assert_array_equal(self.g.route(self.held)[0],self.g.route({"power":self.held["power"]})[0])
    def test_unknown_missing_and_outlier(self):
        x=self.held["power"].copy();x[0]=np.nan;x[1]+=10000
        out,_,_=self.g.route({"power":x});self.assertEqual(out[0],-1);self.assertEqual(out[1],-1)
    def test_uncalibrated_fail_closed(self):
        g=co.StateSupport().fit(self.fit);self.assertTrue((g.route(self.held)[0]==-1).all())
        self.assertFalse(g.calibrate(fixture((4,),79)));self.assertTrue((g.route(self.held)[0]==-1).all())
    def test_calibration_overlap(self):
        g=co.StateSupport().fit(self.fit)
        with self.assertRaises(ValueError):g.calibrate(fixture((1,4)))
        self.assertTrue((g.route(self.held)[0]==-1).all())
    def test_bad_labels(self):
        r=dict(self.fit);r["y"]=1-r["y"]
        with self.assertRaises(ValueError):co.Motor().fit(r)
    def test_personal_budget(self):
        from neuroai.independent_intent import subset
        r=subset(self.held,(self.held["person"]==6)&(self.held["session"]==1))
        b,counts=self.h.adapt(r);self.assertIsNotNone(b);self.assertEqual(counts,[10,10,10])
        before=self.h.coef.copy();self.h.score(r,b);np.testing.assert_array_equal(before,self.h.coef)
        with self.assertRaises(ValueError):self.h.adapt(self.held)
    def test_invalid_consumes_budget(self):
        from neuroai.independent_intent import subset
        r=subset(self.held,(self.held["person"]==6)&(self.held["session"]==1));r["power"][r["trial"]<10]=np.nan
        profile,counts=self.h.adapt(r);self.assertIsNone(profile);self.assertEqual(counts,[0,0,0])
    def test_fallback(self):
        np.testing.assert_allclose(co.fallback([.9,.9,.9,np.nan],[-1,0,2,1],[.2,.2,.2,.2]),[.2,.2,.375,.2])
    def test_mu_beta_does_not_use_low_band(self):
        r=dict(self.held);a=co.features(r,"mu_beta");z=r["power"].copy();z[:,:,0]+=100;r["power"]=z
        np.testing.assert_array_equal(a,co.features(r,"mu_beta"));self.assertEqual(a.shape[1],12)
    def test_paired_denominator_and_block_gate(self):
        a=self.h.score(self.held);b=a.copy();b[0]=np.nan
        m=cb.metrics(self.held,{"a":a,"b":b})
        for x in m.values():
            self.assertFalse(x["qualified"]);self.assertEqual(x["run_identity_auc"],1.);self.assertEqual(x["auc"]["a"],x["auc"]["b"])
    def test_block_shuffle(self):
        r=cb.permute_runs(self.fit,76001)
        for rec in np.unique(r["record"]):
            a=r["record"]==rec;self.assertEqual(len(np.unique(r["task"][a])),1)
        np.testing.assert_array_equal(r["y"],r["task"]!="OSA")
    def test_nonfinite_motor_fails_closed(self):
        x=self.held["power"].copy();x[0]=np.nan
        self.assertTrue(np.isnan(self.h.score({"power":x})[0]))

if __name__=="__main__":unittest.main()
