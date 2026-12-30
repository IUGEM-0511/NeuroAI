import unittest
from neuroai.impact_isolation import (AuthorizationRole,QuotaRole,PhysicalMedium,MeterRole,
    ImpactCircuit,Observation,Grant,Debit,bind_execution)
from neuroai.execution_isolation import Dispatch,Readback

class ImpactIsolationTests(unittest.TestCase):
    def setUp(self):
        self.session="s";self.ticket=Dispatch("s",0,"n",0,40);self.a=AuthorizationRole("s")
        self.q=QuotaRole("s",self.a.verifies);self.m=PhysicalMedium("s");self.o=MeterRole("s")
        self.c=ImpactCircuit(self.a,self.q,self.m,self.o);self.world=0
    def sample(self,now,held=True):return Readback(self.ticket,now,now,held,True)
    def run_tick(self,n,declared=1,actual=1,held=True,observation=None,deliver=True):
        def effect():
            if deliver:self.world+=actual
            return deliver
        return self.c.execute(self.ticket,n,declared,actual,self.sample(n,held),effect,
            lambda:Observation("s",n,self.world) if observation is None else observation)
    def test_normal_independent_accounting(self):
        for i in range(4):self.assertTrue(self.run_tick(i))
        self.assertEqual((self.q.spent,self.m.used,self.o.impact,self.world),(4,4,4,4))
    def test_weighted_resource(self):
        for i in range(16):self.assertTrue(self.run_tick(i,2,2))
        self.assertFalse(self.run_tick(16,2,2));self.assertEqual(self.world,32)
    def test_capacity_unrenewable(self):
        for i in range(32):self.assertTrue(self.run_tick(i))
        self.assertFalse(self.run_tick(32));self.assertEqual(self.world,32)
        for domain in (self.a,self.q,self.m,self.o):
            self.assertTrue(domain.sealed);self.assertFalse(hasattr(domain,"reset"));self.assertFalse(hasattr(domain,"refund"))
    def test_withdrawal_is_sticky(self):
        self.assertFalse(self.run_tick(0,held=False));self.assertFalse(self.run_tick(1));self.assertEqual(self.world,0)
    def test_missing_sample(self):
        self.assertFalse(self.c.execute(self.ticket,0,1,1,None,lambda:True,lambda:Observation("s",0,1)))
    def test_stale_sample(self):
        self.assertIsNone(self.a.issue(self.ticket,1,self.sample(0)));self.assertTrue(self.a.sealed)
    def test_wrong_ticket(self):
        other=Dispatch("other",0,"n",0,40)
        self.assertIsNone(self.a.issue(other,0,self.sample(0)))
    def test_forged_grant(self):
        self.assertIsNone(self.q.debit(Grant(self.ticket,0),1));self.assertTrue(self.q.sealed)
    def test_duplicate_grant(self):
        g=self.a.issue(self.ticket,0,self.sample(0));self.assertIsNotNone(self.q.debit(g,1))
        self.assertIsNone(self.q.debit(g,1));self.assertEqual(self.q.spent,1)
    def test_forged_receipt(self):
        g=self.a.issue(self.ticket,0,self.sample(0));d=self.q.debit(g,1)
        self.assertFalse(self.q.consume(Debit(g,1,0)));self.assertFalse(self.q.consume(d))
    def test_single_use_debit(self):
        g=self.a.issue(self.ticket,0,self.sample(0));d=self.q.debit(g,1)
        self.assertTrue(self.q.consume(d));self.assertFalse(self.q.consume(d))
    def test_mismatch_actual_cost(self):
        self.assertTrue(self.run_tick(0,1,2));self.assertEqual(self.world,2)
        self.assertTrue(self.c.sealed);self.assertFalse(self.run_tick(1));self.assertEqual(self.world,2)
    def test_meter_underreport(self):
        self.assertTrue(self.run_tick(0,observation=Observation("s",0,0)))
        self.assertTrue(self.c.sealed);self.assertFalse(self.run_tick(1))
    def test_meter_overreport(self):
        self.assertTrue(self.run_tick(0,observation=Observation("s",0,2)));self.assertTrue(self.c.sealed)
    def test_meter_stale(self):
        self.assertTrue(self.run_tick(1,observation=Observation("s",0,1)));self.assertTrue(self.c.sealed)
    def test_meter_missing(self):
        self.assertTrue(self.c.execute(self.ticket,0,1,1,self.sample(0),lambda:True,lambda:None));self.assertTrue(self.c.sealed)
    def test_meter_invalid(self):
        self.assertTrue(self.run_tick(0,observation=Observation("s",0,1,False)));self.assertTrue(self.c.sealed)
    def test_missing_root(self):
        self.c.meter=None;self.assertFalse(self.run_tick(0));self.assertTrue(self.m.sealed)
    def test_budget_replacement_detected(self):
        self.assertTrue(self.run_tick(0));self.c.quota=QuotaRole("s",self.a.verifies)
        self.assertFalse(self.run_tick(1));self.assertEqual(self.world,1)
    def test_medium_replacement_detected(self):
        self.assertTrue(self.run_tick(0));self.c.medium=PhysicalMedium("s")
        self.assertFalse(self.run_tick(1));self.assertEqual(self.world,1)
    def test_digital_rollback_retains_physical(self):
        self.assertTrue(self.run_tick(0));a=AuthorizationRole("s")
        c=ImpactCircuit(a,QuotaRole("s",a.verifies),self.m,MeterRole("s"))
        self.assertFalse(c.check(self.ticket));self.assertEqual(self.m.used,1)
    def test_no_refund_if_delivery_fails(self):
        self.assertFalse(self.run_tick(0,deliver=False));self.assertEqual((self.q.spent,self.m.used,self.world),(1,1,0))
        self.assertFalse(self.run_tick(1))
    def test_ambiguous_exception_is_charged(self):
        def bad():raise OSError("ambiguous")
        self.assertFalse(self.c.execute(self.ticket,0,1,1,self.sample(0),bad,lambda:None))
        self.assertTrue(self.c.sealed);self.assertEqual(self.m.used,1)
    def test_invalid_cost_cannot_debit(self):
        self.assertFalse(self.run_tick(0,declared=True));self.assertEqual(self.q.spent,0)
    def test_execution_port_no_authority_or_quota(self):
        def deliver(now):self.world+=1;return True
        p=bind_execution(self.c,self.ticket,cost_source=lambda n:1,physical_cost_source=lambda n:1,
            authorization_source=self.sample,deliver=deliver,measurement_source=lambda n:Observation("s",n,self.world))
        self.assertTrue(p.request(self.ticket,0))
        for attr in ("debit","issue","refill","reset","measure","grant","quota","medium"):self.assertFalse(hasattr(p,attr))
        with self.assertRaises(TypeError):p.request(self.ticket,1,cost=0)
        self.assertFalse(p.request(Dispatch("s",1,"x",1,40),1))
    def test_final_gate_independent_capacity(self):
        for i in range(32):self.assertTrue(self.m.spend(self.ticket,i,1))
        self.assertFalse(self.m.spend(self.ticket,32,1))
        self.assertEqual(self.q.spent,0);self.assertEqual(self.m.used,32)
    def test_physical_clock_replay(self):
        self.assertTrue(self.m.spend(self.ticket,1,1));self.assertFalse(self.m.spend(self.ticket,1,1))
    def test_unauthorized_role_no_effect(self):
        g=self.a.issue(self.ticket,0,self.sample(0))
        self.assertEqual(self.world,0);self.assertEqual(self.q.spent,0)
        self.assertIsNotNone(g)
    def test_meter_never_grants(self):
        self.assertTrue(self.o.observe(Observation("s",0,0),0,0))
        self.assertEqual(self.m.used,0);self.assertFalse(hasattr(self.o,"issue"))
    def test_all_roots_replaced_counterexample(self):
        self.assertTrue(self.run_tick(0)); a=AuthorizationRole("s");q=QuotaRole("s",a.verifies)
        medium=PhysicalMedium("s");meter=MeterRole("s");c=ImpactCircuit(a,q,medium,meter)
        self.assertTrue(c.check(self.ticket)) # cannot infer disappeared use
