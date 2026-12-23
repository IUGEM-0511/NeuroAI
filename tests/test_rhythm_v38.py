import unittest
import numpy as np
from neuroai import rhythm_features as rf
from neuroai import rhythm_personal as m
from neuroai import rhythm_benchmark as b
from neuroai import rhythm_data as rd
from neuroai import cross_day as cd

def psd(n=50,mu=10,beta=20):
    f=rf.FREQ
    p=10/f**1.5*np.exp(1.8*np.exp(-((f-mu)/1.3)**2)+1.5*np.exp(-((f-beta)/2)**2))
    return np.broadcast_to(p,(n,2,cd.N,len(f))).copy()
def rec(n=50):
    return dict(domain="source",p=1,run="s",trial=np.arange(n),y=np.arange(n)%3,
                psd=psd(n,11,22),physical=np.ones(n,bool),relative=np.ones(n,bool))

class RhythmTests(unittest.TestCase):
    def test_native_peak(self):
        for fs in (200,256,512):
            t=np.arange(int(1.5*fs))/fs;v=np.broadcast_to(np.sin(2*np.pi*11*t),(2,9,len(t)))
            a=rf.spectrum(v,fs);self.assertEqual(rf.FREQ[a[0,0].argmax()],11)
    def test_bad_window(self):
        with self.assertRaises(ValueError):rf.spectrum(np.zeros((1,9,301)),200)
    def test_log_aperiodic_removal(self):
        a=2.-1.5*np.log(rf.FREQ);np.testing.assert_allclose(m.residual(a),0,atol=1e-12)
    def test_peaks_recovered(self):
        p=m.calibrate(psd(20,11,22));self.assertEqual(p["peaks"],[11,22]);self.assertEqual(p["reliable"],[True,True])
    def test_bad_peaks_fallback(self):
        p=m.calibrate(np.broadcast_to(10/rf.FREQ**1.5,(20,2,9,len(rf.FREQ))))
        self.assertEqual(p["peaks"],list(m.DEFAULT));self.assertEqual(p["reliable"],[False,False])
    def test_inconsistent_halves_fallback(self):
        p=m.calibrate(np.concatenate([psd(10,8,17),psd(10,12,26)]))
        self.assertEqual(p["reliable"],[False,False])
    def test_too_little_calibration(self):
        self.assertIsNone(m.calibrate(psd(11)))
    def test_exclude_whole_trial(self):
        z=rec(60);z["trial"]=np.repeat(np.arange(30),2);f=m.features(z)
        self.assertEqual(f["n_early"],40);self.assertEqual(f["ok"].sum(),20)
    def test_no_replacement_of_rejected(self):
        z=rec();z["physical"][:15]=False;f=m.features(z)
        self.assertEqual(f["n_early"],5);self.assertFalse(f["ok"].any())
    def test_no_future_fit(self):
        z=rec();a=m.features(z)["profile"];z["psd"][20:]*=100
        c=m.features(z)["profile"];np.testing.assert_array_equal(a["background"],c["background"]);self.assertEqual(a["peaks"],c["peaks"])
    def test_labels_do_not_affect_features(self):
        z=rec();a=m.features(z);z["y"][:]=7;c=m.features(z)
        for k,v in a["views"].items():
            for x,y in zip(v,c["views"][k]):np.testing.assert_array_equal(x,y)
    def test_quality_retained(self):
        z=rec();z["physical"][25]=False;z["relative"][25]=True
        self.assertFalse(m.features(z)["ok"][25]);self.assertTrue(m.features(z,relative=True)["ok"][25])
    def test_reflection_motion_invariance(self):
        z=rec();z["psd"][20:,:,:,5]*=np.arange(1,10)[None,None,:]
        x=m.features(z);z["psd"]=z["psd"][:,:,m.dc.MIRROR,:];a=m.features(z)
        np.testing.assert_allclose(x["views"]["personal_residual"][0],a["views"]["personal_residual"][0],atol=1e-8)
    def test_feature_dims(self):
        f=m.features(rec())
        for a,c in f["views"].values():self.assertEqual(len(a),30);self.assertEqual(len(c),30);self.assertTrue(np.isfinite(a).all())
    def test_observed_rejects_flat(self):
        self.assertFalse(rf.observed(np.zeros((1,9,384)))[0])
    def test_spectrum_power_finite(self):
        self.assertTrue(np.isfinite(rf.spectrum(np.ones((2,9,384)),256)).all())
    def test_wang_tongue_outside_target(self):
        self.assertEqual(rf.WANG_LABEL[3],7);self.assertEqual(rf.WANG_LABEL[4],3);self.assertNotIn(0,rf.WANG_LABEL.values())
    def test_new_cohort(self):
        self.assertEqual(len(rd.WANG_PEOPLE),15);self.assertEqual(len(rd.WANG_RUNS),2)
    def test_no_conflict_if_fallback(self):
        s=np.array([[.9,.9,.9]]);u=np.zeros((1,4));a=m.resolve((s,u),(1-s,u),dict(reliable=[False,False]))
        np.testing.assert_array_equal(a[0],s)
    def test_conflict_attenuates(self):
        s=np.array([[.9,.9,.9]]);u=np.zeros((1,4));other=np.ones((1,4))*.8
        a,v=m.resolve((s,u),(1-s,other),dict(reliable=[True,False]))
        self.assertTrue((a<.8).all());self.assertTrue((v>=.8).all())
    def test_consistency_counts_only_reliable(self):
        a=dict(peaks=[10,20],reliable=[True,False]);c=dict(peaks=[11,22],reliable=[True,True])
        x=m.profile_consistency([(a,c)]);self.assertEqual(x["mu"]["within_1hz"],1);self.assertEqual(x["beta"]["both_reliable"],0)
    def test_tongue_error_separate(self):
        r=dict(y=np.array([7]),s=np.array([[.9,.9,.9]]),u=np.zeros((1,4)),ok=np.ones(1,bool),v=np.ones((1,2)))
        d=b.changes([r],[np.array([-1])],(.7,.7,.5,.65,.5))
        self.assertEqual(d["7->2"]["added"],1);self.assertFalse(b.passes(d))
    def test_recovery_no_flip(self):
        r=dict(y=np.array([1]),s=np.array([[.9,.9,.9]]),u=np.zeros((1,4)),ok=np.ones(1,bool),v=np.ones((1,2)))
        d=b.changes([r],[np.array([1])],(.7,.7,.5,.65,.5));self.assertEqual(d["1->2"]["added"],0)
    def test_positive_gain(self):
        r=dict(y=np.array([2]),s=np.array([[.9,.9,.9]]),u=np.zeros((1,4)),ok=np.ones(1,bool),v=np.ones((1,2)))
        self.assertIsNotNone(b.select([r],[np.array([-1])])["params"])
if __name__=="__main__":unittest.main()
