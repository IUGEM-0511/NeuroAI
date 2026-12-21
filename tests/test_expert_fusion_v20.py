import unittest
import numpy as np
import torch
from neuroai.expert_fusion import (FilterBankCSP,CausalTCN,fit_tcn,causal_summary,QualityWeights,equal_weights,
                                  fit_quality_weights,eog_contamination,tcn_input,WEIGHT_FLOOR)
from neuroai.robust_activity import RobustReference
from neuroai.command_data import CHANNELS,WINDOW

class ExpertFusionTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(20)
    def covs(self,n=50):
        c=len(CHANNELS);x=self.rng.normal(size=(n,5,c,10))
        return (x@x.swapaxes(-1,-2)+np.eye(c)*.1).astype(np.float32)
    def test_csp_source_filters_and_shape(self):
        x=self.covs();y=np.tile(np.arange(5),10)
        f=FilterBankCSP.fit(x,y);self.assertEqual(f.filters.shape,(5,17,20))
        z=f.transform(x);self.assertEqual(z.shape,(50,100));self.assertTrue(np.isfinite(z).all())
    def test_csp_global_scale_invariance(self):
        x=self.covs();f=FilterBankCSP.fit(x,np.tile(np.arange(5),10))
        np.testing.assert_allclose(f.transform(x),f.transform(2*x),atol=1e-5)
    def test_csp_missing_class_fails(self):
        with self.assertRaises(ValueError):FilterBankCSP.fit(self.covs(),np.zeros(50,int))
    def test_tcn_no_future(self):
        net=CausalTCN(6).eval();a=torch.randn(2,4,7);b=a.clone();b[:,3]+=100
        with torch.no_grad():
            torch.testing.assert_close(net.sequence(a)[:,:3],net.sequence(b)[:,:3])
    def test_tcn_train_and_gap_reset(self):
        torch.set_num_threads(1)
        x=self.rng.normal(size=(50,100)).astype(np.float32);ok=np.ones(51,bool);ok[25]=False
        y=np.full(51,-1,int);y[ok]=np.tile(np.arange(5),10)
        enc,f,labels=fit_tcn([dict(tx=x,ok=ok,truth=y)],seed=20,epochs=1)
        self.assertEqual(f.shape,(50,130));self.assertEqual(set(labels),set(range(5)))
        x2=x.copy();x2[:25]+=100
        np.testing.assert_allclose(enc.transform(x,ok)[25:],enc.transform(x2,ok)[25:],atol=1e-6)
    def test_causal_summary(self):
        x=np.array([[1.],[2.],[5.],[9.]]);ok=np.array([True,True,False,True,True])
        z=causal_summary(x,ok);np.testing.assert_allclose(z,[[1,1],[2,1.5],[5,5],[9,7]])
    def test_tcn_features(self):
        z=self.rng.normal(size=(40,855));p=self.rng.normal(size=(40,90));d=self.rng.normal(size=(40,4));r=RobustReference.fit(p,d)
        self.assertEqual(tcn_input(z,p,r).shape,(40,265))
    def test_equal_mix(self):
        a=np.array([[.1,.5,.9]]);q=np.array([[[.7,.1,.1,.1],[.1,.7,.1,.1],[.1,.1,.7,.1]]])
        aa,m,aw,mw=equal_weights().fuse(a,q,np.array([.4]))
        np.testing.assert_allclose(aa,a.mean(1));np.testing.assert_allclose(m,q.mean(1));np.testing.assert_allclose(aw,mw)
    def test_continuous_endpoints(self):
        a=np.tile([.1,.5,.9],(3,1));q=np.tile([.5,.2,.2,.1],(3,3,1))
        w=QualityWeights(np.array([[.8,.1,.1],[.1,.1,.8]]),np.full((2,3),1/3),True)
        aa,_,aw,_=w.fuse(a,q,np.array([0.,.5,1.]))
        np.testing.assert_allclose(aa,[.22,.5,.78]);np.testing.assert_allclose(aw.sum(1),1)
    def test_quality_mix_uses_reliable_expert(self):
        y=np.concatenate([np.tile(np.arange(5),30) for _ in range(3)]+[np.full(60,-1),np.full(60,-1)])
        g=np.concatenate([np.full(150,k) for k in range(3)]+[np.full(60,3),np.full(60,4)])
        s=np.tile([0.,1.],len(y)//2);active=y>0
        a=np.full((len(y),3),.5);q=np.full((len(y),3,4),.25)
        for k,mask in ((0,s==0),(2,s==1)):
            a[mask,k]=np.where(active[mask],.95,.05)
            ix=np.flatnonzero(mask&active);q[ix,k]=.05;q[ix,k,y[ix]-1]=.85
        mix=fit_quality_weights(a,q,s,y,g,dynamic=True);fixed=fit_quality_weights(a,q,s,y,g,dynamic=False)
        self.assertGreater(mix.activity[0,0],mix.activity[0,2]);self.assertGreater(mix.activity[1,2],mix.activity[1,0])
        self.assertGreater(mix.motor[0,0],mix.motor[0,2]);self.assertGreater(mix.motor[1,2],mix.motor[1,0])
        self.assertTrue((mix.motor>=WEIGHT_FLOOR-1e-7).all());np.testing.assert_allclose(fixed.activity[0],fixed.activity[1])
    def test_sparse_quality_fallback(self):
        y=np.concatenate([np.tile(np.arange(5),5) for _ in range(3)]+[np.full(20,-1),np.full(20,-1)])
        g=np.concatenate([np.full(25,k) for k in range(3)]+[np.full(20,3),np.full(20,4)])
        s=np.zeros(len(y));a=np.full((len(y),3),.5);q=np.full((len(y),3,4),.25)
        m=fit_quality_weights(a,q,s,y,g,dynamic=True)
        self.assertFalse(m.dynamic);np.testing.assert_allclose(m.activity[0],m.activity[1]);np.testing.assert_allclose(m.motor[0],m.motor[1])
    def test_invalid_probabilities_rejected(self):
        with self.assertRaises(ValueError):equal_weights().fuse(np.ones((2,3))*1.5,np.full((2,3,4),.25),np.zeros(2))
    def test_eog_real_waveform_injection(self):
        z=self.rng.normal(size=(800,3))
        a=eog_contamination(z,1200,np.random.default_rng(1));b=eog_contamination(z,1200,np.random.default_rng(1))
        np.testing.assert_allclose(a,b);self.assertEqual(a.shape,(1200,17))
        self.assertGreater(np.std(a[:,0]),np.std(a[:,-1]))
if __name__=="__main__":unittest.main()
