import unittest,itertools
from neuroai.revocable_intent import RevocableGate, Phase

def proposed():
    g=RevocableGate()
    g.frame(0,prediction="left",confidence=1.,quality=True)
    return g,g.proposal.token

class RevocableTests(unittest.TestCase):
    def test_prediction_not_authorization(self):
        g,t=proposed()
        for i in range(1,10):
            self.assertIsNone(g.frame(i*100,prediction="left",confidence=1.,quality=True,emit=True))
        self.assertEqual(g.phase,Phase.PROPOSED)
    def test_two_phase_single_use(self):
        g,t=proposed()
        self.assertIsNone(g.frame(100,confirmation_token=t,quality=True,emit=True))
        self.assertEqual(g.phase,Phase.AUTHORIZED)
        self.assertIsNone(g.frame(200,prediction="left",confidence=.8,quality=True,emit=True))
        self.assertIsNone(g.frame(399,prediction="left",confidence=.99,quality=True,emit=True))
        r=g.frame(400,prediction="left",confidence=.99,quality=True,emit=True)
        self.assertEqual((r.token,r.command),(t,"left"))
        self.assertIsNone(g.frame(500,quality=True,emit=True))
        self.assertEqual(g.phase,Phase.EMITTED)
    def test_cancel_priority(self):
        for confirm,stop,quality in itertools.product([False,True],repeat=3):
            g,t=proposed()
            g.frame(100,confirmation_token=t,quality=True)
            r=g.frame(500,prediction="left",confidence=1.,quality=quality,cancellation=True,
                      stop=stop,confirmation_token=t if confirm else None,emit=True)
            self.assertIsNone(r)
            self.assertEqual(g.phase,Phase.STOPPED if stop else Phase.CANCELLED)
    def test_cancel_then_old_token(self):
        g,t=proposed();g.frame(20,cancellation=True,quality=True)
        g.frame(30,prediction="left",confidence=1.,quality=True)
        self.assertNotEqual(t,g.proposal.token)
        self.assertIsNone(g.frame(35,confirmation_token=t,quality=True))
        self.assertEqual(g.phase,Phase.UNCERTAIN)
    def test_stale_and_timeout(self):
        g,t=proposed();g.frame(100,quality=True,confirmation_token=t)
        self.assertIsNone(g.frame(400,quality=True,emit=True));self.assertEqual(g.phase,Phase.UNCERTAIN)
        g,t=proposed()
        self.assertIsNone(g.frame(2000,prediction="left",confidence=1.,quality=True,confirmation_token=t))
        self.assertEqual(g.phase,Phase.EXPIRED)
    def test_quality_and_conflict(self):
        for kw in (dict(quality=False),dict(quality=True,prediction="right",confidence=1.),
                   dict(quality=True,prediction="left",confidence=float("nan")),dict(quality=True,prediction="left",confidence=.1)):
            g,t=proposed();g.frame(100,confirmation_token=t,quality=True)
            self.assertIsNone(g.frame(400,emit=True,**kw));self.assertEqual(g.phase,Phase.UNCERTAIN)
    def test_clock_and_stop_latched(self):
        g,t=proposed();g.frame(100,quality=True)
        with self.assertRaises(ValueError):g.frame(99,quality=True)
        self.assertEqual(g.phase,Phase.STOPPED)
        self.assertIsNone(g.frame(200,prediction="left",confidence=1.,quality=True))
        self.assertIsNone(g.proposal)
    def test_late_refresh_does_not_resurrect(self):
        g,t=proposed();g.frame(100,confirmation_token=t,quality=True)
        self.assertIsNone(g.frame(400,prediction="left",confidence=1.,quality=True,emit=True))
        self.assertEqual(g.phase,Phase.UNCERTAIN)
    def test_foreign_session_token(self):
        g,t=proposed();h,u=proposed();self.assertNotEqual(t,u)
        self.assertIsNone(h.frame(100,confirmation_token=t,quality=True))
        self.assertEqual(h.phase,Phase.UNCERTAIN)
    def test_no_preloaded_authorization(self):
        g=RevocableGate()
        self.assertIsNone(g.frame(0,prediction="left",confidence=1.,quality=True,confirmation_token="fake"))
        self.assertEqual(g.phase,Phase.UNCERTAIN)
