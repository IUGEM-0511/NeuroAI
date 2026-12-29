import unittest
from pathlib import Path
import tempfile,json
import numpy as np
from neuroai import voluntary_evidence_data as d, voluntary_evidence as e

class VoluntaryTests(unittest.TestCase):
    def test_missing_target_never_cancel(self):
        text='onset\tduration\ttrial_type\tstim_file\n1\t0\ttrial_start\t\n4\t0\ttrial_end\t\n10\t0\ttrial_start\t\n11\t0\tTgt2\t\n15\t0\ttrial_end\t\n'
        x,total,missing=d.events(text,5000)
        self.assertEqual((total,missing,len(x)),(2,1,1));self.assertEqual(x[0]["target"],2)
    def test_unknown_marker(self):
        with self.assertRaises(ValueError):d.events('onset\ttrial_type\n1\tunknown\n',1000)
    def test_past_only(self):
        rng=np.random.default_rng(85);x=rng.normal(size=(1500,16))
        y=d.feature(x,200,950);x[950:]=999999
        np.testing.assert_array_equal(y,d.feature(x,200,950))
        self.assertEqual(y.shape,(16,9))
    def test_matching_same_target_and_single_use(self):
        def item(i,t,c=1):return dict(order=i,onset=t,cue=0,target=c)
        pairs=d.matching([item(0,200),item(1,400),item(2,600),item(3,800,2)])
        self.assertEqual(len(pairs),1)
        a,b=pairs[0];self.assertEqual(a["target"],b["target"]);self.assertGreaterEqual(b["onset"]-a["onset"],125)
    def test_empty_cohort_and_admission(self):
        z=np.empty((0,16,9));self.assertEqual(e.feature(z,"combined").shape[0],0)
        self.assertIsNone(e.score(np.empty((0,2)),np.empty((0,2)),np.array([]),np.array([]),np.array([]),np.array([]),True)["metric"])
        self.assertFalse(e.voluntary_cancel_admission(matched_conditions=True,independent_dates=True,controls_pass=True)["admitted"])
        self.assertFalse(e.voluntary_cancel_admission(independently_labeled=True,matched_conditions=True,independent_dates=True,controls_pass=True)["operational_promotion"])
    def test_four_class_real_probe(self):
        rng=np.random.default_rng(8);y=np.tile(np.repeat([1,2,3,4],3),2);p=np.repeat([1,2],12);q=np.repeat([3,4],12);x=np.eye(4)[y-1]+.01*rng.normal(size=(24,4))
        r=e.score(x,x,y,y,p,q,False)
        self.assertGreater(r["metric"],.9)
    def test_reject_truncated_or_clock_invalid(self):
        with self.assertRaises(ValueError):d.events('onset\ttrial_type\n9\ttrial_start\n1\ttrial_end\n',5000)
    def test_dataset_checksum(self):
        import hashlib
        m=dict(size=3,checksum_algorithm="sha256",checksum=hashlib.sha256(b"abc").hexdigest())
        d.check_bytes(b"abc",m)
        with self.assertRaises(ValueError):d.check_bytes(b"xyz",m)
    def test_kinematic_guard_and_modes(self):
        rng=np.random.default_rng(85);x=rng.normal(size=(1000,16));a=rng.normal(size=(1000,3))
        z={"onset":800,"base":100.,"scale":100.}
        self.assertIsNone(d.windows(x,a,z,750,0,durations=(.5,)))
        self.assertIsNotNone(d.windows(x,a,z,700,0,durations=(.5,)))
        self.assertIsNone(d.windows(x,a,z,700,650,durations=(.5,)))
