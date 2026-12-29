import unittest
import numpy as np
from neuroai import decision_evidence as s,decision_evidence_data as d,decision_stop_data as t

class DecisionV84(unittest.TestCase):
    def test_marker_decode(self):
        def ev(code,pos):return {"type":f"S {code:02d}","latency":pos+1}
        events=[ev(30,100),ev(4,5000),ev(6,6000),ev(109,8000),
                ev(4,15000),ev(6,16001),ev(5,25000),ev(7,26000),ev(109,27000),
                ev(4,35000),ev(109,35500),ev(6,36000),ev(9,45000)]
        x,excluded=t.parse_events(events,50000)
        self.assertEqual([a["y"] for a in x],[1,0])
        self.assertEqual(excluded["wrong_multiple_premature"],2)
        self.assertEqual(len(t.match(x)),1)
    def test_event_clock(self):
        for bad in (0,1.5,50):
            with self.assertRaises(ValueError):t.event_rows([{"type":"S  4","latency":bad}],10)
    def test_match_no_reuse_or_mismatch(self):
        def a(n,y,h=0,b=1,ssd=1000):return dict(trial=n,y=y,hand=h,block=b,ssd=ssd,nominal=1000)
        x=[a(1,1),a(2,0),a(3,0),a(4,1,h=1),a(5,1,b=2),a(6,1,ssd=1040)]
        pairs=t.match(x)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0][0]["trial"],1)
    def test_guard_real_emg_proxy(self):
        rng=np.random.default_rng(84);raw=rng.normal(size=(11,15000));go=6000
        raw[9,go+1800:go+3000]*=30
        x=t.activity(raw,go,[9,10]);self.assertEqual(x[2],go+1800)
        row={"go":go,"stop":go+1000,"response":go+3200,"hand":0,"y":1}
        self.assertIsNotNone(t.eligible(raw,row,list(range(9)),[9,10],-100)[0])
        self.assertIsNone(t.eligible(raw,row,list(range(9)),[9,10],75)[0])
    def test_local_features(self):
        rng=np.random.default_rng(85);raw=rng.normal(size=(9,6000))
        x=t.feature(raw,list(range(9)),3000);raw[:,3000:]*=100
        np.testing.assert_array_equal(x,t.feature(raw,list(range(9)),3000))
        self.assertEqual(s.rhythms(x).shape,(15,))
        self.assertEqual(s.combined(x,slice(4,9)).shape,(35,))
    def test_split_and_gate(self):
        x=np.ones((12,2));y=np.tile([0,1],6)
        with self.assertRaises(ValueError):s.evaluate(x,x,y,y,np.repeat([1,2],6),np.repeat([2,3],6))
        m,_=s.evaluate(x[:2],x[:2],y[:2],y[:2],[1,1],[2,2])
        self.assertIsNone(m["auc"])
        g=s.gate(.99,[.5],same_stimulus=True,physical_emg=True,voluntary_labels=False,independent_date=True)
        self.assertFalse(g["admitted"]);self.assertFalse(g["operational_promotion"])
        self.assertFalse(s.gate(.5,[.7],same_stimulus=True,physical_emg=True,voluntary_labels=True,independent_date=True)["admitted"])
    def test_prehension_pair_guards(self):
        x=[dict(trial=0,block=1,grip='PG',latency=300),dict(trial=1,block=1,grip='PG',latency=600),dict(trial=2,block=2,grip='PG',latency=900)]
        self.assertEqual(len(d.pair_trials(x)),1)
        with self.assertRaises(ValueError):d.window(np.zeros((9000,14)),0,1999,0,list(range(14)),anchor=2000,guard=150)
    def test_prehension_onset(self):
        z=np.zeros((13,450));high=np.zeros_like(z,dtype=bool)
        high[:2,120:123]=True
        self.assertEqual(d.onset_from_activity(z,high,1300),(401,"eligible"))
        high[3,95:98]=True
        self.assertIsNone(d.onset_from_activity(z,high,1300)[0])
    def test_permutation_requires_exact_pairs(self):
        x=np.zeros((4,2));y=np.array([0,1,0,1])
        with self.assertRaises(ValueError):s.permutation(x,x,y,y,[1,2,3,4],[5,6,7,8],[0,0,1,1],n=1)
