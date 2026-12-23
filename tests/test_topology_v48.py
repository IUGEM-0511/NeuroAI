import unittest
import numpy as np
from neuroai import topology_data as d,topology as m,topology_benchmark as b,delayed_intent_data as old

def synthetic(p="zhou-1",day=0,run=0,seed=48):
    rng=np.random.default_rng(seed);n=80
    y=np.repeat([0,1,2,3],20);trial=np.arange(n)//2
    x=rng.normal(size=(n,4,15,18))
    for label,ix in ((1,m.RIGHT),(2,m.LEFT),(3,m.MID)):
        for k in ix:x[y==label,:,k,:]*=1.5
    c=x@np.swapaxes(x,-1,-2)+np.eye(15)*.1
    return dict(person=p,domain="zhou",date=day,run=run,cov=c[...,d.TRI[0],d.TRI[1]].astype(np.float32),
      y=y,trial=trial,tick=np.arange(n),phase=np.ones(n,int),ok=np.ones(n,bool))

class TopologyTests(unittest.TestCase):
    def test_disjoint_people_and_manifest_days(self):
        self.assertEqual(sum(map(len,d.SPLIT.values())),20)
        self.assertEqual(len(set().union(*map(set,d.SPLIT.values()))),20)
        self.assertEqual(d.SPLIT["fresh"],tuple(range(13,21)))
        self.assertEqual(d.calibration_day(17),1)
        self.assertEqual({r[2] for r in d.records("fresh") if r[1]==20},{1,5})
        self.assertEqual(len(list(d.records())),147)
    def test_extracted_covariance_spd(self):
        rng=np.random.default_rng(48);x=rng.normal(size=(d.N,1500))*10
        z,ok=d.extract(x,500,np.array([0,500,1000]))
        self.assertTrue(ok.all());self.assertEqual(z.shape,(3,4,120))
        self.assertTrue((np.linalg.eigvalsh(d.unpack(z))>0).all())
    def test_no_future_samples(self):
        rng=np.random.default_rng(48);x=rng.normal(size=(d.N,1000))*10
        a,_=d.extract(x,500,np.array([0]));x[:,500:]+=1000
        b_,_=d.extract(x,500,np.array([0]));np.testing.assert_array_equal(a,b_)
    def test_artifact_reject(self):
        x=np.random.default_rng(48).normal(size=(d.N,1000))
        x[0,100]=500
        z,ok=d.extract(x,500,np.array([0,500]));self.assertEqual(ok.tolist(),[False,True])
        self.assertTrue(np.isnan(z[0]).all())
    def test_reference_ignores_labels(self):
        r=synthetic();a=m.reference([r]);r["y"][:]=2;r["phase"][:]=0
        np.testing.assert_array_equal(a,m.reference([r]))
    def test_reference_reject_low_quality(self):
        r=synthetic();r["ok"][:30]=False;self.assertIsNone(m.reference([r]))
    def test_whitening_identity(self):
        r=m.reference([synthetic()]);np.testing.assert_allclose(m.whiten(r,r),np.broadcast_to(np.eye(d.N),r.shape),atol=1e-7)
        self.assertAlmostEqual(m.drift(r,r),0)
    def test_alignment_is_half_and_requires_prefix(self):
        r=m.reference([synthetic()]);np.testing.assert_allclose(m.mixed_reference(r,2*r),1.5*r)
        self.assertIsNone(m.mixed_reference(r,None))
    def test_topology_midline_vs_lateral(self):
        p=np.zeros((2,4,15));p[1,:,m.MID]=2
        z=m.topology(p).reshape(2,4,-1)
        self.assertTrue((z[1,:,4]>z[0,:,4]).all())
    def test_reliability_stable_vs_shift(self):
        y=np.tile(np.repeat(np.arange(4),3),2);g=np.array(["p"]*24);j=np.repeat([0,6],12)
        x=np.stack([y,y+10*(j==6)],1)
        w=m.reliability(x,y,g,j);self.assertGreater(w[0],w[1])
    def test_sample_one_per_trial(self):
        r=synthetic();ref=m.reference([r]);p,c,y,g,j=m.sample([r],{r["person"]:ref})
        self.assertEqual(len(y),40);self.assertEqual(set(y),{0,1,2,3})
        self.assertEqual(c.shape,(40,4,15,15))
    def test_csp_features_and_models(self):
        r=synthetic();ref=m.reference([r]);mdl=m.Models([r],{r["person"]:ref})
        c=d.unpack(r["cov"][:3]);z=mdl.predict(c,ref)
        self.assertEqual(set(z),set(m.METHODS[:-1]))
        self.assertEqual(len(mdl.csp.filters_),24)
        self.assertEqual(mdl.csp.transform(m.whiten(c,ref)).shape,(3,96))
        for v in z.values():
            for a in v.values():self.assertTrue(((a>=0)&(a<=1)).all())
    def test_personal_hold_separate_and_prefix_causal(self):
        r=[synthetic(run=i,seed=48+i) for i in range(3)]
        shared=m.Models(r,{r[0]["person"]:m.reference(r[:2])})
        s=m.person_setup(r,shared)
        self.assertEqual([x["run"] for x in s["train"]],[0,1]);self.assertEqual([x["run"] for x in s["hold"]],[2])
        later=[synthetic(day=6,run=i,seed=60+i) for i in range(3)]
        a,di=m.score(later,shared,s,True)
        self.assertEqual([x["run"] for x in a["power"]],[1,2])
        self.assertTrue(di[0]["aligned"])
        later[-1]["cov"]*=4
        z,_=m.score(later,shared,s,True)
        np.testing.assert_array_equal(a["aligned_fusion"][0]["motion"],z["aligned_fusion"][0]["motion"])
    def test_missing_prefix_alignment_abstains(self):
        r=[synthetic(run=i,seed=50+i) for i in range(3)]
        shared=m.Models(r,{r[0]["person"]:m.reference(r[:2])});s=m.person_setup(r,shared)
        later=[synthetic(day=6,run=1),synthetic(day=6,run=2)]
        a,di=m.score(later,shared,s,True);self.assertFalse(di[0]["aligned"])
        self.assertTrue(np.isnan(a["aligned_fusion"][0]["motion"]).all())
        self.assertFalse(b.commands(a["aligned_fusion"],b.FIXED)[0].any())
    def test_risk_no_selection_abstains(self):
        r=synthetic();n=len(r["ok"])
        r.update({k:np.ones(n)*.5 for k in ("motion","direction","left","right","foot","right_vs_foot")})
        s={k:[r] for k in m.METHODS};p,_=b.select(s,(1.01,1.01));self.assertIsNone(p)
        self.assertFalse(b.picked(s,p)[0].any())

if __name__=="__main__":unittest.main()
