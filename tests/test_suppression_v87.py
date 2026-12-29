import unittest
import numpy as np
from neuroai.continuous_authorization import ContinuousAuthorizationGate,Witness
from neuroai.revocable_intent import Phase
from neuroai.revision_guard import RevisionEvidence
from neuroai.authorization_replay import replay
from neuroai.suppression_evidence_data import trials,windows,NAMES
from neuroai.suppression_evidence import duplicate_audit

CLEAR=dict(prediction="left",confidence=.99,quality=True,revision=RevisionEvidence.CLEAR)
class GateTests(unittest.TestCase):
    def setup_gate(self,lease=150,strict=True):
        g=ContinuousAuthorizationGate(lease_ms=lease,ttl_ms=1000,grace_ms=50,spacing_ms=50,require_current_witness=strict)
        self.assertIsNone(g.frame(0,**CLEAR));t=g.proposal.token
        self.assertIsNone(g.frame(50,**CLEAR,witness=Witness(t,0,50,True),emit=True))
        return g,t
    def test_no_neural_authority(self):
        g=ContinuousAuthorizationGate();g.frame(0,**CLEAR)
        for t in (50,100,150):self.assertIsNone(g.frame(t,**CLEAR,emit=True))
        self.assertEqual(g.phase,Phase.PROPOSED)
    def test_renewal_valid(self):
        g,t=self.setup_gate()
        self.assertIsNotNone(g.frame(100,**CLEAR,emit=True,witness=Witness(t,1,100,True)))
        self.assertIsNone(g.frame(125,**CLEAR,emit=True))
        self.assertIsNone(g.frame(150,**CLEAR,emit=True))
        self.assertIsNotNone(g.frame(175,**CLEAR,witness=Witness(t,2,175,True),emit=True))
    def test_exact_expiry_even_renewal(self):
        g,t=self.setup_gate()
        self.assertIsNone(g.frame(200,**CLEAR,witness=Witness(t,1,200,True),emit=True));self.assertEqual(g.phase,Phase.EXPIRED)
    def test_cancel_and_stop_priority(self):
        for k,v in (("cancel",Phase.CANCELLED),("stop",Phase.STOPPED)):
            g,t=self.setup_gate()
            self.assertIsNone(g.frame(100,**CLEAR,witness=Witness(t,1,100,True),emit=True,**{k:True}));self.assertEqual(g.phase,v)
    def test_release_witness(self):
        g,t=self.setup_gate()
        self.assertIsNone(g.frame(100,**CLEAR,emit=True,witness=Witness(t,1,100,False)))
        self.assertEqual(g.phase,Phase.CANCELLED)
    def test_wrong_sequence_clock_token(self):
        for f in (lambda t:Witness(t,0,100,True),lambda t:Witness(t,2,100,True),lambda t:Witness(t,1,99,True),lambda t:Witness("wrong",1,100,True)):
            g,t=self.setup_gate();self.assertIsNone(g.frame(100,**CLEAR,witness=f(t),emit=True));self.assertEqual(g.phase,Phase.UNCERTAIN)
    def test_uncertainty_clears_token(self):
        g,t=self.setup_gate();bad=dict(CLEAR,revision=RevisionEvidence.SUSPECTED)
        self.assertIsNone(g.frame(100,**bad,emit=True));self.assertEqual(g.phase,Phase.UNCERTAIN)
        g.frame(125,**CLEAR)
        self.assertNotEqual(g.proposal.token,t)
        self.assertIsNone(g.frame(150,**CLEAR,witness=Witness(t,1,150,True),emit=True))
    def test_direction_change(self):
        g,t=self.setup_gate();self.assertIsNone(g.frame(100,**dict(CLEAR,prediction="right"),emit=True));self.assertIsNone(g.proposal)
    def test_non_monotonic_and_invalid(self):
        g,t=self.setup_gate()
        with self.assertRaises(ValueError):g.frame(50,**CLEAR)
        self.assertEqual(g.phase,Phase.STOPPED)
        g,t=self.setup_gate();self.assertIsNone(g.frame(100,**dict(CLEAR,quality=1),emit=True))
        self.assertEqual(g.phase,Phase.UNCERTAIN)
    def test_absolute_expiry_with_renewal(self):
        g,t=self.setup_gate()
        for i,now in enumerate(range(100,1000,50),start=1):self.assertIsNotNone(g.frame(now,**CLEAR,witness=Witness(t,i,now,True),emit=True))
        self.assertIsNone(g.frame(1000,**CLEAR,witness=Witness(t,i+1,1000,True),emit=True))
    def test_replay_late(self):
        self.assertEqual(replay(555,0,250)["after"],0)
        self.assertGreater(replay(555,None,250)["after"],0)
        self.assertLess(replay(555,None,100)["after"],replay(555,None,500)["after"])
        self.assertLess(replay(555,None,250)["last_late_ms"],250)
        self.assertEqual(replay(555,None,250,strict=True)["after"],0)

class DataTests(unittest.TestCase):
    def test_native_event_integrity(self):
        text="onset\tduration\ttrial_type\tvalue\tresponse_time\n0.5\t0\tnogo_stim_block1\t1\tn/a\n1.5\t0\tresponse_nogo_withhold_block1\t10\t1.0\n"
        status=np.zeros(1000);status[256]=1;status[768]=10
        a,e=trials(text,status);self.assertEqual(len(a),1);self.assertEqual(a[0][2:4],(1,0))
        status[256]=2
        with self.assertRaises(ValueError):trials(text,status)
    def test_future_window_no_effect(self):
        x=np.random.default_rng(87).normal(size=(600,len(NAMES)))*10
        a=windows(x,250,512);x[353:]=1e8
        np.testing.assert_array_equal(a,windows(x,250,512))
    def test_date_duplicate(self):
        rows=[dict(path=f"sub-001/ses-0{i}/eeg/sub-001_ses-0{i}_events.tsv",checksum="same") for i in (1,2)]
        self.assertEqual(duplicate_audit(rows)["exact_event_checksum_matches"],1)
        self.assertFalse(duplicate_audit(rows)["admit_independent_date"])

if __name__=="__main__":unittest.main()
