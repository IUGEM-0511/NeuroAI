import unittest
import numpy as np
from neuroai import separability as s, spatial_ocular as so
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

class SeparabilityTests(unittest.TestCase):
    def records(self,seed=0,leads=2):
        rng=np.random.default_rng(seed);n=32;fs=250
        e=rng.normal(0,5,(n,leads,fs));x=rng.normal(0,3,(n,4,fs))+e[:,:1]*.8
        return dict(x=x,e=e,opt=np.repeat([0,1,2,3],8),group=np.arange(n))
    def test_missing_types(self):
        a=self.records()
        d=s.diagnostics(a,a,a,250,False,2,False)
        self.assertIn("type labels unavailable",d["vertical"]["reasons"])
        self.assertIn("no independently randomized ocular x motor conditions",d["mixed"]["reasons"])
    def test_single_lead_not_identified(self):
        a,b,c=[self.records(i,1) for i in range(3)]
        d=s.diagnostics(a,b,c,250,True,1,True)
        for k in s.TYPES.values():
            self.assertEqual(d[k]["status"],"unidentified")
            self.assertIn("independent physical axes absent or rank deficient",d[k]["reasons"])
    def test_missing_group_request(self):
        a=self.records();b={k:v[:8] for k,v in a.items()}
        d=s.diagnostics(a,b,b,250,True,2,True)
        self.assertEqual(d["blink"]["deficits"],[0,8,8])
    def test_guard_raw_and_invalid(self):
        raw=np.array([[.5,.4,.1],[.1,.8,.1],[.5,.1,.4],[.5,.1,.4],[.5,.1,.4]])
        cand=np.tile([.1,.1,.8],(5,1));wit=np.array([[.9,.8,.2],[.9,.1,.9],[.9,.1,.9],[np.nan,.1,.9],[.3,.1,.9]])
        a=s.guard(raw,cand,wit)
        np.testing.assert_array_equal(a[[0,1,3,4]],raw[[0,1,3,4]])
        np.testing.assert_array_equal(a[2],cand[2])
        with self.assertRaises(ValueError):s.guard(raw,cand,wit,.5)
    def test_pair_metric_separate(self):
        f=np.array([[4.],[0.],[5.],[0.]])
        c=f.copy();c[[0,2]]=1
        raw=np.array([[.8,.1,.1],[.1,.8,.1],[.1,.8,.1],[.1,.8,.1]])
        p=raw.copy();p[2]=[.8,.1,.1]
        d=s.pair_decisions(f,c,np.array([[0,1],[2,3]]),np.ones(4,int),raw,p)
        self.assertEqual((d["closer"],d["closer_still_incorrect"],d["closer_lost"]),(2,1,1))
    def test_exact_attribution(self):
        rng=np.random.default_rng(4);names=(so.MOTOR[0],)
        f=rng.normal(size=(200,24));y=np.argmax(np.c_[f[:,0],f[:,1],f[:,2]],axis=1)
        scale=StandardScaler().fit(f);head=LogisticRegression(C=100).fit(scale.transform(f),y)
        raw=f[:5].copy();corr=raw.copy();corr[:,1]+=20
        a=head.predict_proba(scale.transform(raw));b=head.predict_proba(scale.transform(corr))
        d=s.attribute(raw,corr,a,b,np.zeros(5,int),np.ones(5,bool),head,scale,names)
        self.assertGreater(d["false"]["n"],0);self.assertLess(d["max_log_odds_error"],1e-5)
        self.assertAlmostEqual(d["false"]["sum"],d["false"]["absolute"]+d["false"]["relative"])
    def test_no_template_no_witness(self):
        names=("C3","C4")
        w=s.Witness(names,250,False)
        self.assertTrue(np.isnan(w.predict(np.zeros((3,8)))).all())
    def test_factorial_schedule(self):
        a=s.schedule(2,2,4)
        self.assertEqual(len(a),96)
        self.assertEqual(a,s.schedule(2,2,4));self.assertNotEqual(a,s.schedule(3,2,4))
        for day in range(1,5):
            for block in (1,2):
                b=[x for x in a if x["date"]==day and x["block"]==block]
                self.assertEqual(len({(x["task"],x["ocular"]) for x in b}),12)
        self.assertEqual({x["partition"] for x in a},{"fit","tune","check","held"})
        with self.assertRaises(ValueError):s.schedule(dates=2)
if __name__=="__main__":unittest.main()
