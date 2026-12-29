import unittest
import numpy as np
from neuroai.termination_validation import planned_terminal,duplicate_timing,waveform,EEG
from neuroai.gait_motion_validation import contrast,rank

class TerminationTests(unittest.TestCase):
    def test_planned_terminal_has_two_taps_and_new_trial(self):
        e={"lastRegular_tap_idx":np.array([2]),"taps_times":np.array([0.,1.,2.,3.,6.]),
           "lastRegular_tap_time":np.array([1.]),"stopSig_times":np.array([1.7]),"taps_nr":np.array([1,2,3,4,1])}
        self.assertEqual(planned_terminal(e,0),(3.,1.))
        e["taps_nr"][-1]=5;self.assertIsNone(planned_terminal(e,0))
        e["taps_nr"][-1]=1;e["taps_times"][-1]=3.6;self.assertIsNone(planned_terminal(e,0))
    def test_suspicious_shared_timing(self):
        a=np.arange(8.)*10;b=a+.065
        self.assertTrue(duplicate_timing(a,b))
        b[4]+=1;self.assertFalse(duplicate_timing(a,b))
    def test_feature_cutoff(self):
        rng=np.random.default_rng(77);w={k:rng.normal(size=2000) for k in EEG+("FDI","Goni","Pres")};w["sampleRate"]=1000
        a=waveform(w,1.)
        for k in EEG+("FDI","Goni","Pres"):w[k][1150:]=1e99
        b=waveform(w,1.)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
    def test_contrast_time_cancellation(self):
        p=np.array([10.,4.,12.]);w=np.array([[1.,.25,.75]])
        self.assertEqual(rank(contrast(p,w)),.5)
if __name__=="__main__":unittest.main()
