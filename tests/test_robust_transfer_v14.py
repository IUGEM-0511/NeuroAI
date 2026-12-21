import unittest
import numpy as np
import torch
from neuroai.robust_transfer import (trial_split,adaptive_weights,choose_model,combine,
                                    fit_temperature,temperature_scale,choose_threshold,selective,
                                    selective_metrics,calibration_metrics,fit_transformer,
                                    RobustTransferClassifier,CANDIDATES)

class RobustTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(14)
        cls.x=rng.normal(size=(60,855)).astype(np.float32)
        cls.y=np.tile(np.arange(5),12)
        cls.model=fit_transformer(cls.x,cls.y,epochs=1)
        cls.p=np.full((60,5),.05);cls.p[np.arange(60),cls.y]=.8

    def test_trial_groups(self):
        y=[];t=[]
        for state in range(1,5):
            for i in range(4):
                y.extend([0,state,state]);t.extend([10*state+i]*3)
        y=np.array(y);t=np.array(t)
        a,b=trial_split(y,t)
        self.assertFalse((a&b).any());self.assertTrue((a|b).all())
        self.assertTrue(set(t[a]).isdisjoint(set(t[b])))
        self.assertEqual(set(y[a]),set(range(5)))
        self.assertEqual(set(y[b]),set(range(5)))

    def test_adaptive_weights_and_candidates(self):
        poor=np.roll(self.p,1,axis=1);ss=np.stack([self.p,poor])
        w=adaptive_weights(self.y,ss)
        np.testing.assert_allclose(w.sum(),1)
        self.assertGreater(w[0],w[1]);self.assertGreaterEqual(w[1],.25)
        out=combine(ss,self.p,poor,poor,self.p,w)
        self.assertEqual(set(out),set(CANDIDATES))
        self.assertIn(choose_model(self.y,out),CANDIDATES)
        for p in out.values():np.testing.assert_allclose(p.sum(1),1,atol=1e-6)

    def test_transformer_source_scaler_and_scores(self):
        p=self.model.predict(self.x[:5])
        self.assertEqual(p.shape,(5,5))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        np.testing.assert_allclose(self.model.scaler.mean_,self.x.mean(0),atol=1e-6)
        with self.assertRaises(ValueError):self.model.predict(np.zeros((1,12)))

    def test_temperature_preserves_classes(self):
        temp=fit_temperature(self.y,self.p)
        self.assertTrue(.5<=temp<=5)
        q=temperature_scale(self.p,temp)
        np.testing.assert_array_equal(q.argmax(1),self.p.argmax(1))
        np.testing.assert_allclose(q.sum(1),1,atol=1e-8)
        self.assertLessEqual(calibration_metrics(self.y,q)["nll"],calibration_metrics(self.y,self.p)["nll"])

    def test_rejection_and_coverage(self):
        p=np.full((5,5),.2);p[0]=[.8,.05,.05,.05,.05]
        labels,ok=selective(p,.5)
        np.testing.assert_array_equal(labels,[0,-1,-1,-1,-1])
        m=selective_metrics(np.arange(5),p,.5)
        self.assertEqual(m["accepted"],1);self.assertEqual(m["coverage"],.2)
        self.assertEqual(m["accepted_accuracy"],1.)
        self.assertEqual(m["correct_fraction_all"],.2)
        self.assertIsNone(m["accepted_macro_class_accuracy"])
        self.assertIsNone(selective_metrics(np.arange(5),p,.99)["accepted_accuracy"])
        self.assertGreaterEqual((self.p.max(1)>=choose_threshold(self.y,self.p)).mean(),.6)

    def test_invalid_confidence_fails(self):
        for p in (np.full((1,5),np.nan),np.ones((1,5)),np.array([[-.1,.2,.3,.3,.3]])):
            with self.assertRaises(ValueError):selective(p,.5)
        with self.assertRaises(ValueError):temperature_scale(self.p,0)

    def test_consent(self):
        with self.assertRaises(ValueError):
            RobustTransferClassifier.fit([],None,None,None,None)
        with self.assertRaises(ValueError):
            RobustTransferClassifier.fit([],None,None,None,None,consent=True)

if __name__=="__main__":unittest.main()
