import unittest
import numpy as np
from neuroai.noise_aware import (augment,fit_background,_weights_background,gate_threshold,
                                apply_policy,fit_noise_aware,NoiseAwareTransferClassifier,
                                augment_features)
from neuroai.command_model import describe
from neuroai.transfer_model import fit_alignment
from neuroai.noise_aware_benchmark import TRAIN_REST,VALID_REST,TEST_REST

class NoiseAwareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(15)
        cls.z=rng.normal(size=(80,16)).astype(np.float32)
        cls.y=np.tile(np.arange(5),16)
        cls.raw=rng.normal(size=(40,17,375)).astype(np.float32)

    def test_augmentation_deterministic(self):
        a=augment(self.raw,np.random.default_rng(15));b=augment(self.raw,np.random.default_rng(15))
        self.assertEqual(a.shape,self.raw.shape)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.allclose(a,self.raw))
        with self.assertRaises(ValueError):augment(np.zeros_like(self.raw),np.random.default_rng(15))

    def test_augmented_provenance(self):
        y=np.tile(np.arange(5),8)
        ref=fit_alignment(describe(self.raw))
        z,ay,ok=augment_features(self.raw,y,ref,np.random.default_rng(15))
        self.assertEqual(len(z),ok.sum())
        np.testing.assert_array_equal(ay,y[ok])
        self.assertEqual(z.shape[1],855)

    def test_rest_splits(self):
        a,b,c=map(set,(TRAIN_REST,VALID_REST,TEST_REST))
        self.assertTrue(a.isdisjoint(b) and b.isdisjoint(c) and a.isdisjoint(c))
        self.assertEqual((len(a),len(b),len(c)),(20,10,20))

    def test_background_weighting(self):
        y=np.array([0,0,1,1,1,1])
        w=_weights_background(y,4,100.)
        self.assertAlmostEqual(w[:len(y)][y==0].sum(),25.)
        self.assertAlmostEqual(w[:len(y)][y==1].sum(),50.)
        self.assertAlmostEqual(w[len(y):].sum(),25.)
        m=fit_background(self.z,self.y,self.z[:20]+10,self.y[:20],self.z[:30]-10)
        np.testing.assert_allclose(m.scaler.mean_,self.z.mean(0),atol=1e-6)
        np.testing.assert_allclose(m.predict(self.z[:3]).sum(1),1,atol=1e-7)

    def test_threshold_and_joint_policy(self):
        y=np.array([0,0,1,2,3,4]);p=np.array([.1,.2,.7,.8,.9,.95]);rest=np.array([.1,.2,.3,.4])
        t=gate_threshold(y,p,rest)
        self.assertGreaterEqual((p[y>0]>=t).mean(),.4)
        scores=np.full((4,5),.025);scores[np.arange(4),[0,1,2,3]]=.9
        labels,ok=apply_policy(scores,.5,np.array([True,True,False,True]),np.array([.1,.3,.9,.9]),.7)
        np.testing.assert_array_equal(labels,[0,-1,-1,3])
        np.testing.assert_array_equal(ok,[True,False,False,True])
        with self.assertRaises(ValueError):apply_policy(scores,.5,np.ones(4),np.ones(4),.5)

    def test_full_trial_grouped_fit(self):
        rng=np.random.default_rng(15)
        y=[];trial=[]
        for state in range(1,5):
            for i in range(4):y.extend([0,state,state]);trial.extend([state*10+i]*3)
        y=np.array(y);trial=np.array(trial);x=rng.normal(size=(len(y),16))
        a=x+rng.normal(0,.1,x.shape)
        m=fit_noise_aware(self.z,self.y,self.z+.1,self.y,x,y,a,y,np.arange(len(y)),trial,
                          self.z[:30]-2,self.z[30:50]-2)
        p,labels,ok=m.predict(x[:4],np.array([True,False,True,True]))
        self.assertEqual(p.shape,(4,5));self.assertFalse(ok[1]);self.assertEqual(labels[1],-1)
        np.testing.assert_allclose(p.sum(1),1,atol=1e-7)
        with self.assertRaises(ValueError):
            fit_noise_aware(self.z,self.y,self.z+.1,self.y,x,y,a,y,np.arange(len(y))+1,trial,self.z[:30],self.z[30:50])

    def test_consent(self):
        with self.assertRaises(ValueError):NoiseAwareTransferClassifier.fit([],None,None,None,None,None,None)
        with self.assertRaises(ValueError):NoiseAwareTransferClassifier.fit([],None,None,None,None,None,None,consent=True)

if __name__=="__main__":unittest.main()
