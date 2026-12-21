import unittest
import numpy as np
import torch
from neuroai.temporal_transformer import (
    context_indices,gather_context,pack_source,CausalTemporalTransformer,
    fit_source_transformer,encoder_features,fit_personal_heads,choose_personal_weight,
    shift_strata,choose_adaptive_policy,adaptive_decisions,CONTEXT,GROSS_MARGIN)


class TemporalV17Tests(unittest.TestCase):
    def test_context_resets_and_uses_past_only(self):
        ok=np.array([True,True,False,True,True,True])
        np.testing.assert_equal(context_indices(ok,3),[[-1,-1,0],[-1,0,1],[-1,-1,2],[-1,2,3],[2,3,4]])
        self.assertRaises(ValueError,context_indices,np.array([False]))

    def test_padding_presence(self):
        z=np.arange(12,dtype=np.float32).reshape(3,4);ix=np.array([[-1,0],[0,1],[1,2]])
        x=gather_context(z,ix)
        np.testing.assert_equal(x[0,0],0);np.testing.assert_equal(x[0,1,:-1],z[0])
        np.testing.assert_equal(x[:,-1,-1],1)

    def test_no_cross_record_history_or_label_filtered_context(self):
        r=dict(z=np.ones((3,90),np.float32),ok=np.ones(3,bool),truth=np.array([0,-1,1]))
        z,ix,y=pack_source([r,r])
        np.testing.assert_equal(y,[0,1,0,1])
        np.testing.assert_equal(ix[1,-3:],[0,1,2])
        np.testing.assert_equal(ix[2,-3:],[-1,-1,3])

    def test_attention_cannot_see_future_tokens(self):
        torch.manual_seed(9);net=CausalTemporalTransformer(12).eval()
        x=torch.randn(3,CONTEXT,13);other=x.clone();other[:,2:]+=30
        with torch.inference_mode():
            a=net.sequence(x);b=net.sequence(other)
        torch.testing.assert_close(a[:,:2],b[:,:2],atol=1e-6,rtol=1e-6)

    def test_small_training_and_personal_head(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(4);y=np.tile(np.arange(5),8);x=rng.normal(size=(len(y),96)).astype(np.float32)
        r=dict(z=x,ok=np.ones(len(y),bool),truth=y)
        enc,sx,sy,_=fit_source_transformer([r],seed=4,epochs=1)
        p,f=encoder_features(enc,x,r["ok"])
        self.assertEqual(p.shape,(len(y),5));np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        self.assertEqual(f.shape,sx.shape);np.testing.assert_equal(sy,y)
        heads=fit_personal_heads(sx,sy,f,y);po,lo=heads.components(f)
        np.testing.assert_allclose(po.sum(1),1,atol=1e-6);np.testing.assert_allclose(lo.sum(1),1,atol=1e-6)

    def test_weight_selection(self):
        y=np.tile(np.arange(5),4);good=np.eye(5)[y];bad=np.eye(5)[(y+1)%5]
        self.assertEqual(choose_personal_weight(y,good,bad),0.)
        self.assertIn(choose_personal_weight(y,bad,good),(.5,.75,1.))

    def test_strata_and_gross_rejection(self):
        upper=np.ones(4);z=np.stack([upper-.1,upper+.1,upper+GROSS_MARGIN+.01])
        s=shift_strata(z,upper);np.testing.assert_equal(s,[0,1,-1])
        p=np.tile(np.eye(5)[2],(3,1));a=np.full(3,.95)
        pol={str(k):dict(enabled=True,confidence=.5,activity=.5) for k in (0,1)}
        np.testing.assert_equal(adaptive_decisions(p,a,s,pol),[2,2,-1])

    def test_adaptive_calibration_and_sparse_fail_closed(self):
        y=np.tile(np.arange(5),20);p=np.eye(5)[np.where(y==0,1,y)]
        a=np.where(y==0,.1,.9);s=np.repeat([0,1],50)
        rp=np.tile(np.eye(5)[1],(40,1));ra=np.full(40,.1);rs=np.repeat([0,1],20)
        policy=choose_adaptive_policy(y,p,a,s,rp,ra,rs,minimum=5)
        self.assertTrue(policy["0"]["enabled"] and policy["1"]["enabled"])
        d=adaptive_decisions(p,a,s,policy)
        self.assertTrue((d[y==0]<0).all());self.assertTrue((d[y>0]==y[y>0]).all())
        sparse=choose_adaptive_policy(y,p,a,s,rp,ra,np.zeros(len(rp),int),minimum=5)
        self.assertFalse(sparse["1"]["enabled"])
        self.assertTrue((adaptive_decisions(p,a,s,sparse)[s==1]<0).all())

if __name__=="__main__":unittest.main()
