import unittest
import numpy as np
from neuroai import predecision as s,predecision_data as d,predecision_emg as e
from neuroai.predecision_benchmark import POLICY

class FakeRaw:
    n_times=2000
    def __init__(self):self.calls=[]
    def get_data(self,picks,start,stop):
        self.calls.append((start,stop))
        t=np.arange(start,stop)/500
        return np.tile(np.sin(2*np.pi*10*t),(9,1))*1e-6

class TestPredecision(unittest.TestCase):
    def test_guard(self):
        raw=FakeRaw();x=d.segment(raw,900,guard_anchor=1000)
        self.assertEqual(raw.calls,[(650,900)]);self.assertEqual(x.shape,(9,7))
        with self.assertRaises(ValueError):d.segment(raw,901,guard_anchor=1000)
        with self.assertRaises(ValueError):d.segment(raw,100)
    def test_matching_no_reuse(self):
        a=[(0,"go",0,0,1000,1200,900),(1,"go",0,0,2000,2200,1000),
           (2,"nogo",0,0,3000,-1,910),(3,"nogo",0,0,4000,-1,990)]
        p=d.match(a);self.assertEqual([(x[0],y[0],rt) for x,y,rt in p],[(0,2,200),(1,3,200)])
    def test_short_reaction_excluded(self):
        a=[(0,"go",0,0,1000,1124,900),(1,"nogo",0,0,2000,-1,900)]
        self.assertEqual(d.match(a),[])
    def test_passive_optional_start(self):
        rows=[dict(sample=str(1000+i*2000),onset=str((1000+i*2000)/500),trial_type="cue",value="1") for i in range(30)]
        rows.append(dict(sample="62000",onset="124",trial_type="task end",value="10"))
        self.assertEqual(len(d.passive_trials(rows,64000)),30)
        rows.insert(0,dict(sample="0",onset="0",trial_type="task start",value="9"))
        self.assertEqual(len(d.passive_trials(rows,64000)),30)
        rows[1]["value"]="2"
        with self.assertRaises(ValueError):d.passive_trials(rows,64000)
    def test_candidate_ignores_nuisance(self):
        rng=np.random.default_rng(1);a=rng.normal(size=(4,9,7));b=a.copy();b[:,3:]+=100;b[:,:3,4]+=100;b[:,:3,6]+=100
        np.testing.assert_allclose(s.central(a),s.central(b))
        self.assertFalse(np.allclose(s.artifact(a),s.artifact(b)))
    def test_gate_blocks_proxy(self):
        self.assertFalse(s.gate(.99,[.50],False,True,True)["admitted"])
        self.assertFalse(s.gate(.55,[.60],True,True,True)["admitted"])
        self.assertFalse(s.gate(.99,[.50],True,True,False)["admitted"])
        self.assertFalse(s.gate(.99,[None],True,True,True)["admitted"])
        self.assertFalse(s.gate(.99,[.50],True,True,True)["operational_promotion"])
    def test_emg_features_and_no_future(self):
        rng=np.random.default_rng(2);a=rng.normal(size=(13,64))
        self.assertEqual(e.features(a).shape,(13,5))
        with self.assertRaises(ValueError):e.features(a[:,:63])
        self.assertEqual(len(e.detect(np.zeros((3,1000)))),0)
    def test_emg_concurrent_label(self):
        rng=np.random.default_rng(3)
        z,y,st=e.concurrent_audit(rng.normal(size=(13,5625)),rng.normal(size=(3,5625)))
        self.assertEqual(z.shape,(len(y),13,5));self.assertEqual(set(y),{0,1})
        self.assertTrue(np.all(np.diff(st)>=64))
    def test_cohorts(self):
        self.assertFalse(set(d.FIT)&set(d.HELD));self.assertFalse(set(e.FIT)&set(e.HELD))
        self.assertEqual(POLICY["version"],"8.3.0")
if __name__=="__main__":unittest.main()
