import unittest
from neuroai.vector_impact import *
from neuroai.vector_protection_audit import isolated,calibration
from neuroai.vector_impact_stress import dependency_audit
from neuroai.execution_isolation import Dispatch

def ticket(t=0,session="s"):return Dispatch(session,0,"n",t,t+1)
class VectorTests(unittest.TestCase):
    def make(self,interval=False):
        return VectorCircuit(VectorBudget("s"),VectorMedium("s"),IntervalMeter("s",allow_interval=interval))
    def run_effect(self,c,t=0,upper=STEP,physical=Impact(1,1,1,1),obs=None):
        return c.execute(ticket(t),t,upper,physical,lambda:True,lambda:VectorObservation("s",t,c.medium.used) if obs is None else obs)
    def test_invalid(self):
        for v in (Impact(-1,1,1,1),Impact(True,1,1,1),Impact(1,1.0,1,1)):
            self.assertFalse(v.valid());self.assertFalse(v.le(LIMIT))
            with self.assertRaises(ValueError):v.add(ZERO)
    def test_no_tradeoff(self):
        self.assertFalse(Impact(0,49,0,0).le(LIMIT))
        self.assertFalse(Impact(0,0,0,49).le(LIMIT))
    def test_step(self):
        for v in (ZERO,Impact(2,1,1,1),Impact(1,4,1,1),Impact(1,1,3,1),Impact(1,1,1,4),Impact(1,0,1,1)):
            self.assertFalse(valid_step(v))
    def test_add(self):self.assertEqual(STEP.add(STEP),Impact(2,6,4,6))
    def test_predebit(self):
        b=VectorBudget("s");r=b.reserve(ticket(),0,STEP)
        self.assertEqual(b.used,STEP);self.assertTrue(b.consume(r));self.assertFalse(b.consume(r));self.assertEqual(b.used,STEP)
    def test_fake_receipt(self):
        b=VectorBudget("s");r=b.reserve(ticket(),0,STEP)
        self.assertFalse(b.consume(VectorReceipt(r.ticket,r.tick,r.cost,r.cumulative)));self.assertTrue(b.sealed)
    def test_other_session(self):
        b=VectorBudget("s");self.assertIsNone(b.reserve(ticket(session="x"),0,STEP))
    def test_stale(self):
        b=VectorBudget("s");self.assertIsNone(b.reserve(ticket(),1,STEP))
    def test_replay(self):
        c=self.make();self.assertTrue(self.run_effect(c));self.assertFalse(self.run_effect(c))
    def test_individual_limits(self):
        r=isolated()
        for key,value in r.items():
            if key!="ledger_underdeclared":
                self.assertTrue(value["within"]);self.assertTrue(value["sealed"])
                self.assertEqual(value["accepted"],32 if key.startswith("effects") else 16)
        self.assertTrue(r["ledger_underdeclared"]["violation"])
    def test_fixed_capacity(self):
        c=self.make()
        for t in range(16):self.assertTrue(self.run_effect(c,t))
        self.assertFalse(self.run_effect(c,16));self.assertEqual(c.budget.used,Impact(16,48,32,48))
    def test_no_credit(self):
        c=self.make();self.assertTrue(self.run_effect(c));self.assertEqual(c.budget.used,STEP)
        self.assertEqual(c.medium.used,Impact(1,1,1,1))
    def test_physical_excursion(self):
        c=self.make();self.assertFalse(self.run_effect(c,physical=Impact(1,4,1,1)));self.assertTrue(c.sealed)
    def test_budget_rollback(self):
        c=self.make();self.run_effect(c);c.budget=VectorBudget("s");self.assertFalse(self.run_effect(c,1))
    def test_medium_rollback(self):
        c=self.make();self.run_effect(c);c.medium=VectorMedium("s");self.assertFalse(self.run_effect(c,1))
    def test_meter_rollback(self):
        c=self.make();self.run_effect(c);c.meter=IntervalMeter("s");self.assertFalse(self.run_effect(c,1))
    def test_missing_role(self):
        c=self.make();c.meter=None;self.assertFalse(self.run_effect(c))
    def test_interval(self):
        c=self.make(True);self.assertTrue(self.run_effect(c,obs=VectorObservation("s",0,Impact(1,2,0,2))));self.assertFalse(c.sealed)
    def test_strict(self):
        c=self.make();self.assertTrue(self.run_effect(c,obs=VectorObservation("s",0,Impact(1,2,0,2))));self.assertTrue(c.sealed)
    def test_error_excess(self):
        c=self.make(True);self.assertTrue(self.run_effect(c,obs=VectorObservation("s",0,Impact(1,3,1,1))));self.assertTrue(c.sealed)
    def test_wrong_count(self):
        c=self.make(True);self.run_effect(c,obs=VectorObservation("s",0,Impact(2,1,1,1)));self.assertTrue(c.sealed)
    def test_observation_wrong_session(self):
        c=self.make();self.run_effect(c,obs=VectorObservation("x",0,Impact(1,1,1,1)));self.assertTrue(c.sealed)
    def test_missing_observation(self):
        c=self.make();self.assertTrue(c.execute(ticket(),0,STEP,STEP,lambda:True,lambda:None));self.assertTrue(c.sealed)
    def test_uncertain_delivery(self):
        c=self.make();self.assertFalse(c.execute(ticket(),0,STEP,STEP,lambda:False,lambda:None));self.assertEqual(c.budget.used,STEP);self.assertTrue(c.sealed)
    def test_undercharge(self):
        c=self.make();self.assertFalse(self.run_effect(c,upper=Impact(1,1,1,1),physical=STEP));self.assertTrue(c.sealed);self.assertEqual(c.medium.used,ZERO)
    def test_request_surface(self):
        c=self.make();p=bind_request(c,ticket(),upper_source=lambda t:STEP,physical_source=lambda t:STEP,deliver=lambda t:True,measure=lambda t:VectorObservation("s",t,c.medium.used))
        self.assertFalse(hasattr(p,"reserve"));self.assertTrue(p.request(ticket(),0));self.assertFalse(p.request(ticket(),0))
    def test_dependency(self):
        a=dependency_audit();self.assertFalse(a["actual_python_shared_host"]["declared_redundancy"])
        self.assertTrue(a["idealized_domains"]["declared_redundancy"])
        for k in ("untested_coupling","missing_coast","missing_axis"):self.assertFalse(a[k]["declared_redundancy"])
        self.assertTrue(all(not v["real_independence_verified"] for v in a.values()))
    def test_calibration(self):
        r=calibration(4)
        self.assertEqual(r["clean_interval"]["delivered"],48)
        self.assertEqual(r["absolute_noise_interval"]["detected_episodes"],0)
        self.assertEqual(r["absolute_noise_strict"]["detected_episodes"],4)
        self.assertEqual(r["bias_interval"]["detected_episodes"],4)
        self.assertEqual(r["drift_interval"]["detected_episodes"],4)
        self.assertEqual(r["forged_common_origin_interval"]["cumulative_violations"],4)
