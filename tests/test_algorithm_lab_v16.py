import unittest
import numpy as np
from neuroai.algorithm_lab import (
    adaptive_filter,causal_scores,fit_paired_denoiser,fit_riemannian,
    choose_personal_weight,choose_policy,joint_decisions,compose_scores,
    fit_linear_transfer,GEOMETRY_DIM,CANDIDATES,EMA_CURRENT,
)
from neuroai.command_data import CHANNELS,WINDOW,RATE,quality


class AlgorithmLabTests(unittest.TestCase):
    def test_adaptive_filter_bounded_and_quality_valid(self):
        rng=np.random.default_rng(7);t=np.arange(WINDOW)/RATE
        x=(10*np.sin(2*np.pi*10*t)+rng.normal(0,5,(3,len(CHANNELS),WINDOW))).astype(np.float32)
        y=adaptive_filter(x)
        self.assertEqual(y.shape,x.shape)
        self.assertTrue(quality(y).all())
        f=np.fft.rfftfreq(WINDOW,1/RATE);hi=(f>=45)&(f<=100)
        self.assertLess(np.square(np.abs(np.fft.rfft(y,axis=-1)[...,hi])).sum(),
                        np.square(np.abs(np.fft.rfft(x,axis=-1)[...,hi])).sum())
        self.assertRaises(ValueError,adaptive_filter,np.zeros_like(x))

    def test_causal_filter_has_no_future_and_resets(self):
        p=np.eye(5)[[1,2,3,4]]
        mask=np.array([True,True,False,True,True])
        a=causal_scores(p,mask)
        b=p.copy();b[-1]=np.eye(5)[0]
        np.testing.assert_allclose(a[:3],causal_scores(b,mask)[:3])
        np.testing.assert_allclose(a[1],EMA_CURRENT*p[1]+(1-EMA_CURRENT)*p[0])
        np.testing.assert_equal(a[2],p[2])
        np.testing.assert_allclose(a.sum(1),1)
        self.assertRaises(ValueError,causal_scores,p,np.ones(3,bool))

    def test_paired_denoising_is_deterministic(self):
        rng=np.random.default_rng(8);a=rng.normal(size=(90,24)).astype(np.float32);b=a+rng.normal(0,.2,a.shape)
        enc=fit_paired_denoiser(a,b,dim=8)
        enc2=fit_paired_denoiser(a,b,dim=8)
        x=enc.features(b)
        self.assertEqual(x.shape,(90,32));self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x,enc2.features(b),rtol=1e-5,atol=1e-5)
        self.assertRaises(ValueError,fit_paired_denoiser,a,b[:-1])

    def test_log_euclidean_centroid_discriminates_separated_classes(self):
        rng=np.random.default_rng(9);y=np.repeat(np.arange(5),12)
        x=rng.normal(0,.1,(len(y),GEOMETRY_DIM)).astype(np.float32)
        for i in range(5):x[y==i,i*10:(i+1)*10]+=3
        model=fit_riemannian(x,y,x,y)
        p=model.predict(x)
        self.assertTrue(np.array_equal(y,p.argmax(1)));np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        self.assertRaises(ValueError,fit_riemannian,x[:,:20],y,x[:,:20],y)

    def test_personal_blend_calibration(self):
        y=np.tile(np.arange(5),6);p=np.eye(5)[(y+1)%5];l=np.eye(5)[y]
        self.assertIn(choose_personal_weight(y,p,l),(.5,.75))
        self.assertEqual(choose_personal_weight(y,l,p),0.)

    def test_policy_applies_guard_and_activity(self):
        p=np.eye(5)[[1,2,0,3]];a=np.array([.9,.1,.1,.9]);g=np.array([True,True,True,False])
        np.testing.assert_array_equal(joint_decisions(p,.5,a,.5,g),[1,-1,0,-1])

    def test_policy_selected_on_calibration_and_rest(self):
        y=np.tile(np.arange(5),10)
        p=np.eye(5)[np.where(y==0,1,y)]
        a=np.where(y==0,.1,.9);g=np.ones(len(y),bool)
        rp=np.tile(np.eye(5)[1],(20,1));ra=np.full(20,.1);rg=np.ones(20,bool)
        q=choose_policy(y,p,a,g,rp,ra,rg)
        self.assertEqual(q["calibration_correct_active"],1)
        self.assertEqual(q["calibration_idle_active"],0)
        self.assertEqual(q["validation_rest_active"],0)

    def test_all_candidate_scores_normalized(self):
        p=np.tile(np.eye(5)[1],(7,1));q=np.tile(np.eye(5)[2],(7,1));v=np.ones(7,bool)
        out=compose_scores(p,q,q,q,q,v,.5)
        self.assertEqual(set(out),set(CANDIDATES))
        for scores in out.values():np.testing.assert_allclose(scores.sum(1),1)
        np.testing.assert_equal(out["combined"].argmax(1),2)

    def test_console_summary_after_metrics_write(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from neuroai.algorithm_benchmark import print_summary
        data={"noise":{"0":{"methods":{"baseline":{"forced":{"mean_subject_balanced_accuracy":.432},"joint":{"correct_active_fraction_quality_valid":.123}}}}},"external_rest_test":{"eyes_open":{"methods":{"baseline":{"active_fraction_all":.0004}}}}}
        out=StringIO()
        with redirect_stdout(out):print_summary(data)
        self.assertIn("43.2",out.getvalue())
        self.assertIn("0.04",out.getvalue())

    def test_linear_transfer_and_personal(self):
        rng=np.random.default_rng(10);y=np.repeat(np.arange(5),8);x=np.eye(5)[y]+rng.normal(0,.02,(len(y),5))
        for personal in (False,True):
            clf=fit_linear_transfer(x,y,x,y,personal=personal)
            np.testing.assert_equal(clf.predict(x).argmax(1),y)


if __name__=="__main__":unittest.main()
