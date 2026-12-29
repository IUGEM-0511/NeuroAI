import unittest
import numpy as np
from neuroai.voluntary_stop_data import parse_author,pair_candidates,segment,header,GROUPS,marker

class StopDataTests(unittest.TestCase):
    def test_author_parse_not_execute(self):
        s="""subjectdata.signalpoint.WalkWS.EEG_signal = 1000;
subjectdata.events_filt.WalkWS(1).task = 'Selected stop';
subjectdata.events_filt.WalkWS(1).start = 9;
subjectdata.events_filt.WalkWS(1).end = 11;
%subjectdata.events_filt.WalkWS(2).task = 'Selected_stop';
"""
        ev,delay=parse_author(s);self.assertEqual(ev,[(1,"Selected_stop",9.,11.)]);self.assertEqual(delay,1.)
    def test_pair_excludes_short_and_overlap(self):
        events=[(1,"Walk",1,4),(2,"Selected_stop",5,5.5),(3,"Selected_stop",6,8),(4,"Walk",10,14),(5,"Selected_stop",18,20)]
        s,w=pair_candidates(events,0,30)
        self.assertEqual(s,[(5,18)]);self.assertEqual(len(w),2)
    def test_marker_alignment(self):
        s="onset\tduration\ttrial_type\tvalue\tsample\n1\t0\tMoblab\tM  1\t1000\n5\t0\tMoblab\tM  1\t5000"
        self.assertEqual(marker(s),[1000,5000]);self.assertRaises(ValueError,marker,s.splitlines()[0])
    def test_feature_qc_and_no_future_samples(self):
        names=list(dict.fromkeys(sum([list(g) for g in GROUPS.values()],[])))
        names+=["other"+str(i) for i in range(58-len(names))]
        ch=[(n,.1) for n in names]
        rng=np.random.default_rng(96);raw=rng.integers(-50,50,(9000,58),dtype=np.int16)
        a=segment(raw,5,0,ch);self.assertIsNotNone(a);self.assertEqual(a["central"].shape,(2,28))
        raw[4750:]=32767
        b=segment(raw,5,0,ch);np.testing.assert_array_equal(a["central"],b["central"])
        raw[:,names.index("GA_R2")]=0
        self.assertIsNone(segment(raw,5,0,ch));self.assertIsNotNone(segment(raw,5,0,ch,True))
        self.assertIsNone(segment(raw,1,0,ch))
if __name__=="__main__":unittest.main()
