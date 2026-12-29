import csv,pickle
import numpy as np
import unittest
import tempfile
from pathlib import Path
from neuroai.revision_evidence_data import parse,match_pairs,Restricted,safe_array,Trial
from neuroai.revision_guard import RevisionGuard,RevisionEvidence as R
from neuroai.revocable_intent import Phase

def f(g,t,**kw):
    return g.frame(t,revision=R.CLEAR,prediction="left",confidence=.99,quality=True,**kw)

def proposed():
    g=RevisionGuard(grace_ms=100,freshness_ms=250)
    f(g,0);return g,g.proposal.token

class RevisionTests(unittest.TestCase):
    def test_neural_clear_does_not_authorize(self):
        g,token=proposed()
        assert f(g,100,emit=True) is None and g.phase is Phase.PROPOSED
        assert f(g,101,confirmation_token=token) is None and g.phase is Phase.AUTHORIZED
        assert f(g,200,emit=True) is None
        assert f(g,201,emit=True).command=="left"
    
    def test_cancel_priority_and_stale_token(self):
        g,t=proposed();f(g,1,confirmation_token=t)
        assert g.frame(101,revision=R.SUSPECTED,confirmation_token=t,quality=True,emit=True) is None
        assert g.phase is Phase.UNCERTAIN and g.last_revision_evidence is R.SUSPECTED
        f(g,102)
        assert g.proposal.token!=t
        assert f(g,103,confirmation_token=t) is None and g.phase is Phase.UNCERTAIN
        g,t=proposed();f(g,1,confirmation_token=t)
        assert f(g,101,cancellation=True,emit=True) is None and g.phase is Phase.CANCELLED
    
    def test_unknown_fails_closed(self):
        for status in (R.UNCERTAIN,None,"clear",True):
            g,t=proposed();f(g,1,confirmation_token=t)
            assert g.frame(101,revision=status,quality=True,emit=True) is None
            assert g.phase is Phase.UNCERTAIN and g.proposal is None
    
    def test_stop_priority_and_clock(self):
        g,t=proposed()
        assert g.frame(1,revision=R.SUSPECTED,stop=True,cancellation=True) is None and g.phase is Phase.STOPPED
        assert f(g,2) is None
        with self.assertRaises(ValueError):f(g,2)
    
    def test_restricted_pickle(self):
        import io,os
        with self.assertRaises(pickle.UnpicklingError):Restricted(io.BytesIO(pickle.dumps(os.system))).load()
        with self.assertRaises(pickle.UnpicklingError):safe_array(b"1234",np.dtype("O"),(1,),"C")
        with self.assertRaises(pickle.UnpicklingError):safe_array(b"1",np.dtype("f8"),(2,),"C")
        a=np.arange(5)
        assert np.array_equal(Restricted(io.BytesIO(pickle.dumps(a,protocol=5))).load(),a)
    
    def test_behavior_chronology(self):
        tmp_path=Path(tempfile.mkdtemp())
        p=tmp_path/"beh.csv";keys="trial trial_onset stim_onset mv_onset r1 trial_offset rt_chmind stim_int ch_mind stim_dir".split()
        with p.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
            for i,label,lag in [(0,1,1.2),(1,0,0),(2,1,8),(3,0,1)]:
                t=10*i;w.writerow(dict(zip(keys,[i,t,t+1,t+2,t+6,t+8,t+2+lag if label or lag else 0,1.5,label,1])))
        rows,n=parse(p)
        assert n==2 and len(rows)==2 and len(match_pairs(rows))==1
