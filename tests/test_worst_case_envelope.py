import unittest
from neuroai.worst_case_envelope import *
from neuroai.worst_case_envelope_audit import report,LOW,HIGH

def ticket(session="s",expiry=64):
    return Dispatch(session,0,"n",0,expiry)

class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.t=ticket();self.rating=Rating(self.t,"low",LOW,True)
        self.g=WorstCaseEnvelope(RetainedRail("s"),LocalStage("s",1))
    def execute(self,tick=0,status=True,rating=None,emit=lambda c:True):
        return self.g.execute(self.t,tick,rating or self.rating,LocalHold(self.t,tick,status),emit)
    def test_virtual_material_saturation(self):
        self.assertEqual(bounded_virtual_effect(HIGH,STEP),STEP)
        self.assertEqual(bounded_virtual_effect(HIGH,LOW),LOW)
        self.assertEqual(bounded_virtual_effect(LOW,STEP),LOW)
    def test_invalid_demand(self):
        for x in (None,ZERO,Impact(1,-1,2,1),Impact(True,1,1,1),Impact(2,1,1,1)):
            with self.assertRaises(ValueError):bounded_virtual_effect(x,LOW)
    def test_invalid_ceiling(self):
        for c in (None,ZERO,HIGH):
            with self.assertRaises(ValueError):bounded_virtual_effect(LOW,c)
    def test_predebit(self):
        def emit(c):
            self.assertEqual(self.g.rail.used,LOW);self.assertEqual(self.g.stage.used,LOW);return True
        self.assertTrue(self.execute(emit=emit))
    def test_no_refund(self):
        self.assertFalse(self.execute(emit=lambda c:False));self.assertEqual(self.g.rail.used,LOW)
        self.assertTrue(self.g.closed);self.assertFalse(self.execute(1))
    def test_ambiguous_exception(self):
        def bad(c):raise RuntimeError()
        self.assertFalse(self.execute(emit=bad));self.assertEqual(self.g.rail.used,LOW)
    def test_unknown_rating(self):
        self.assertFalse(self.execute(rating=Rating(self.t,"unknown",LOW,False)))
    def test_wrong_ticket(self):
        self.assertFalse(self.execute(rating=Rating(ticket("x"),"low",LOW,True)))
    def test_rating_change(self):
        self.assertTrue(self.execute());self.assertFalse(self.execute(1,rating=Rating(self.t,"other",STEP,True)))
    def test_duplicate_tick(self):
        self.assertTrue(self.execute());self.assertFalse(self.execute())
    def test_revoke(self):
        self.assertFalse(self.execute(status=False));self.assertFalse(self.execute(1))
    def test_boolean_tick(self):
        self.assertFalse(self.execute(True))
    def test_stale_status(self):
        self.assertFalse(self.g.execute(self.t,1,self.rating,LocalHold(self.t,0,True),lambda c:True))
    def test_invalid_status(self):
        self.assertFalse(self.g.execute(self.t,0,self.rating,LocalHold(self.t,0,True,False),lambda c:True))
    def test_missing_status(self):
        self.assertFalse(self.g.execute(self.t,0,self.rating,None,lambda c:True))
    def test_status_wrong_ticket(self):
        self.assertFalse(self.g.execute(self.t,0,self.rating,LocalHold(ticket("x"),0,True),lambda c:True))
    def test_capacity(self):
        for t in range(32):self.assertTrue(self.execute(t))
        self.assertFalse(self.execute(32));self.assertEqual(self.g.rail.used,Impact(32,32,32,32))
    def test_single_capacity_reset(self):
        self.assertTrue(self.execute());self.g.rail=RetainedRail("s")
        self.assertFalse(self.execute(1));self.assertEqual(self.g.reason,"retained_history_disagreement")
    def test_single_stage_reset(self):
        self.assertTrue(self.execute());self.g.stage=LocalStage("s",1)
        self.assertFalse(self.execute(1))
    def test_session_mismatch(self):
        self.assertTrue(WorstCaseEnvelope(RetainedRail("x"),LocalStage("s",1)).closed)
    def test_one_time_pulse(self):
        r=RetainedRail("s");p=r.reserve(self.t,0,LOW)
        self.assertTrue(r.consume(p));self.assertFalse(r.consume(p));self.assertEqual(r.used,LOW)
    def test_wrong_pulse(self):
        r=RetainedRail("s");p=r.reserve(self.t,0,LOW)
        self.assertFalse(r.consume(Pulse(p.ticket,p.tick,p.ceiling,p.cumulative)));self.assertTrue(r.closed)
    def test_missing_pending(self):
        r=RetainedRail("s");self.assertFalse(r.consume(None))
    def test_no_second_reservation_before_consume(self):
        r=RetainedRail("s");self.assertIsNotNone(r.reserve(self.t,0,LOW));self.assertIsNone(r.reserve(self.t,1,LOW))
    def test_lease_expiry(self):
        self.g.stage=LocalStage("s",4)
        self.assertTrue(self.execute());self.assertTrue(self.execute(1))
        for t in (2,3):self.assertTrue(self.g.execute(self.t,t,self.rating,None,lambda c:True))
        self.assertFalse(self.g.execute(self.t,4,self.rating,None,lambda c:True))
    def test_midstage_negative(self):
        self.g.stage=LocalStage("s",4);self.assertTrue(self.execute());self.assertFalse(self.execute(1,False))
    def test_stage_bounds(self):
        for s in (0,5,True,1.2):
            with self.assertRaises(ValueError):LocalStage("s",s)
    def test_port_binding(self):
        p=bind_material(self.g,self.t,self.rating,status_source=lambda t:LocalHold(self.t,t,True),emit=lambda t,c:True)
        self.assertTrue(p.request(self.t,0));self.assertFalse(p.request(ticket("x"),1))
    def test_local_exception(self):
        def bad(t):raise ValueError()
        p=bind_material(self.g,self.t,self.rating,status_source=bad,emit=lambda t,c:True)
        self.assertFalse(p.request(self.t,0));self.assertTrue(self.g.closed)
    def test_audit(self):
        r=report();self.assertEqual(r["phase_cases"],400)
        self.assertTrue(all(x["max_post"]<=x["bound"] for x in r["stage"]))
        c={x["name"]:x for x in r["capacity"]}
        self.assertEqual(c["rated_low"]["unmodified"],32);self.assertEqual(c["fixed_low"]["unmodified"],16)
        self.assertTrue(c["wrong_rating"]["cumulative_violation"]);self.assertTrue(c["uncoupled_high"]["single_violation"])
        self.assertEqual(c["rated_high"]["unmodified"],0);self.assertFalse(c["rated_high"]["single_violation"])
