import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroai.command_data import WINDOW
from neuroai.command_model import describe
from neuroai.command_benchmark import write
from neuroai.adaptive_model import (fit_adaptive,predict_adaptive,AdaptiveGate,run_adaptive,
    parallel_counts,choose_classification,choose_policies,policy_grid)
from neuroai.adaptive_stream import AdaptiveStream,load_adaptive_profile
from neuroai.adaptive_benchmark import trial_counts

POLICY={"active":.7,"intent":.5,"margin":.05,"dwell":2,"release":.3,
        "release_windows":2,"cooldown":3,"risk_weight":.75,"smooth":.6}
I=np.array([.85,.05,.05,.05])


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng=np.random.default_rng(27)
        cls.x=cls.rng.normal(size=(42,17,WINDOW)).astype(np.float32)
        cls.y=np.tile(np.arange(-2,5),6)
        cls.f=describe(cls.x);cls.m=fit_adaptive(cls.f,cls.y)

    def test_probabilities(self):
        for w in (0.,.5,1.):
            p,a,b,i=predict_adaptive(self.f,self.m,.75,w)
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-7)
            np.testing.assert_allclose(p[:,0],1-w*a-(1-w)*b,atol=1e-7)
            self.assertTrue((p>=0).all())

    def test_gate_release_and_invalid(self):
        g=AdaptiveGate(POLICY)
        self.assertEqual(g.step(.95,.95,I),0)
        self.assertEqual(g.step(.95,.95,I),1)
        self.assertTrue(all(g.step(.95,.95,I)==0 for _ in range(8)))
        for _ in range(8):self.assertEqual(g.step(0,0,I,False),0)
        self.assertIsNone(g.a)
        self.assertEqual(g.step(.95,.95,I),0)
        for _ in range(5):g.step(.01,.01,I)
        self.assertTrue(any(g.step(.99,.99,I)>0 for _ in range(5)))

    def test_vector_grid_matches_scalar(self):
        n=120;rng=np.random.default_rng(143)
        a=rng.random(n);b=rng.random(n);i=rng.dirichlet([.5]*4,n)
        y=rng.integers(-2,5,size=n);ok=rng.random(n)>.13
        records=[{"person":1,"active":a,"fixation":b,"tangent":i,"csp":i,"truth":y,"ok":ok}]
        policies=list(policy_grid())[::31]
        for p,z in zip(policies,parallel_counts(records,.75,policies)[1]):
            codes,_=run_adaptive(a,b,i,ok,p)
            expected=[]
            for mask in (y==0,y==-1,y==-2,y>0,y>0):
                expected.extend([mask.sum(),(mask&(codes>0)&((codes==y) if len(expected)==6 else True)).sum()])
            np.testing.assert_array_equal(z,expected)

    def test_selection_uses_t_records(self):
        y=np.tile(np.array([0,0,1,1,1,-1,-1,-1,2,2,2,-2,-2,-2,3,3,3,-1,-1,4,4,4]),2)
        a=np.where(y>0,.98,.01);i=np.full((len(y),4),.04)
        for j,k in enumerate(y):i[j,max(0,k-1)]=.88
        r=[{"person":s,"active":a,"fixation":a,"tangent":i,"csp":i,"truth":y,"ok":np.ones(len(y),bool)} for s in (1,2)]
        iw,cw,_,_=choose_classification(r)
        p,ps,base,v,n,k=choose_policies(r,iw)
        self.assertGreater(n,100);self.assertTrue(v["constraints_met"])
        self.assertGreater(v["correct_active_event_rate"],0)
        self.assertEqual(set(ps),{1,2});self.assertGreaterEqual(k,0)

    def test_stream_chunk_parity_and_profile(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.json"
            write(path,{"format":"neuroai-adaptive-v1","models":{1:self.m},"policies":{1:POLICY},
                        "intent_weight":.75,"classification_risk_weight":.5})
            args=load_adaptive_profile(path,1)
            with self.assertRaises(PermissionError):AdaptiveStream(*args)
            a=AdaptiveStream(*args,consent=True);b=AdaptiveStream(*args,consent=True)
            x=self.rng.normal(size=(17,1100)).astype(np.float32)
            aa=a.push(x,start_index=0);bb=b.push(x[:,:437],start_index=0)+b.push(x[:,437:],start_index=437)
            np.testing.assert_allclose([r["scores"] for r in aa],[r["scores"] for r in bb])
            self.assertEqual([r["command"] for r in aa],[r["command"] for r in bb])
            b.stop();self.assertEqual(b.push(x,start_index=1100),[])

    def test_no_future_samples(self):
        x=self.rng.normal(size=(17,900)).astype(np.float32)
        a=AdaptiveStream(self.m,.75,.5,POLICY,consent=True).push(x,start_index=0)
        x[:,500:]*=100
        b=AdaptiveStream(self.m,.75,.5,POLICY,consent=True).push(x,start_index=0)
        np.testing.assert_allclose([r["scores"] for r in a[:2]],[r["scores"] for r in b[:2]])
        self.assertEqual([r["command"] for r in a[:2]],[r["command"] for r in b[:2]])

    def test_trial_scoring(self):
        ends=np.array([1000,1125,1250,3000,3125,3250])
        truth=np.array([1,1,1,2,2,2]);cmd=np.array([0,1,1,0,1,0])
        n,issued,delays=trial_counts(ends,truth,cmd,np.array([0,2000]))
        self.assertEqual((n,issued,len(delays)),(2,2,1))
        self.assertEqual(delays,[2.0])

if __name__=="__main__":unittest.main()
