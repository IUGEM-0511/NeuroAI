import unittest
from neuroai.independent_observability import *
from neuroai.observability_audit import minimum,measurement,dependencies
from neuroai.execution_isolation import Dispatch

A=Origin("A",frozenset(("a","clock_a")));B=Origin("B",frozenset(("b","clock_b")))
LOW=Impact(1,1,1,1);HIGH=Impact(1,4,3,4)
def ticket(t=0,s="s"):return Dispatch(s,t,str(t),t,t+1)
class OriginTests(unittest.TestCase):
    def make(self,typed=False):return TerminalEnvelope(IndependentPath("s",A),IndependentPath("s",B),typed=typed)
    def run_effect(self,g,t=0,step=LOW,p=None,q=None,read_a=None,read_b=None,deliver=lambda:True):
        a=ticket(t);before=g.a.seen.low;after=before.add(step)
        p=Prospect(a,t,"A",exact(before),exact(step)) if p is None else p
        q=Prospect(a,t,"B",exact(before),exact(step)) if q is None else q
        return g.execute(a,t,p,q,deliver,read_a or (lambda:Readback(a,t,"A",exact(after))),read_b or (lambda:Readback(a,t,"B",exact(after))))
    def test_interval(self):
        self.assertTrue(exact(LOW).overlaps(Interval(LOW,STEP)))
        self.assertFalse(exact(LOW).overlaps(exact(STEP)))
        self.assertFalse(Interval(STEP,LOW).valid());self.assertFalse(Interval(ZERO,Impact(True,1,1,1)).valid())
    def test_shared_origin(self):
        g=TerminalEnvelope(IndependentPath("s",A),IndependentPath("s",Origin("B",frozenset(("a",)))))
        self.assertTrue(g.sealed);self.assertEqual(g.reason,"declared_shared_origin")
    def test_duplicate_id(self):
        g=TerminalEnvelope(IndependentPath("s",A),IndependentPath("s",Origin("A",B.domains)))
        self.assertTrue(g.sealed)
    def test_session(self):
        g=TerminalEnvelope(IndependentPath("s",A),IndependentPath("x",B));self.assertTrue(g.sealed)
    def test_fixed(self):
        g=self.make();self.assertTrue(self.run_effect(g));self.assertEqual(g.a.used,STEP)
        self.assertEqual(g.b.used,STEP);self.assertEqual(g.a.seen,exact(LOW))
    def test_typed(self):
        g=self.make(True);self.assertTrue(self.run_effect(g));self.assertEqual(g.a.used,LOW)
    def test_union_not_intersection(self):
        g=self.make(True);a=ticket();p=Prospect(a,0,"A",exact(ZERO),Interval(LOW,Impact(1,3,1,1)))
        q=Prospect(a,0,"B",exact(ZERO),Interval(LOW,Impact(1,1,1,3)))
        self.assertTrue(self.run_effect(g,p=p,q=q));self.assertEqual(g.a.used,Impact(1,3,1,3))
    def test_shared_lie_not_proven(self):
        g=self.make(True);self.assertTrue(self.run_effect(g));self.assertFalse(g.sealed)
        # Neither report reveals an unobserved high real effect.
    def test_incompatible_sources(self):
        g=self.make();q=Prospect(ticket(),0,"B",exact(ZERO),exact(STEP))
        self.assertFalse(self.run_effect(g,q=q));self.assertEqual(g.reason,"independent_origin_disagreement")
    def test_step_overshoot(self):
        g=self.make();self.assertFalse(self.run_effect(g,p=Prospect(ticket(),0,"A",exact(ZERO),exact(HIGH))))
        self.assertEqual(g.a.used,ZERO)
    def test_missing(self):
        g=self.make();self.assertFalse(g.execute(ticket(),0,None,None,lambda:True,lambda:None,lambda:None));self.assertTrue(g.sealed)
    def test_origin_spoof(self):
        g=self.make();self.assertFalse(self.run_effect(g,p=Prospect(ticket(),0,"B",exact(ZERO),exact(LOW))))
    def test_stale(self):
        g=self.make();self.assertFalse(self.run_effect(g,p=Prospect(ticket(),-1,"A",exact(ZERO),exact(LOW))))
    def test_bool_tick(self):
        g=self.make();self.assertFalse(self.run_effect(g,p=Prospect(ticket(),False,"A",exact(ZERO),exact(LOW))))
    def test_wrong_ticket(self):
        g=self.make();self.assertFalse(self.run_effect(g,p=Prospect(ticket(1),0,"A",exact(ZERO),exact(LOW))))
    def test_replay(self):
        g=self.make();self.assertTrue(self.run_effect(g));self.assertFalse(self.run_effect(g))
    def test_single_root_reset(self):
        g=self.make();self.run_effect(g);g.a=IndependentPath("s",A)
        self.assertFalse(self.run_effect(g,1))
    def test_both_roots_reset_observable(self):
        g=self.make();self.run_effect(g);g=self.make()
        a=ticket(1);p=Prospect(a,1,"A",exact(LOW),exact(LOW));q=Prospect(a,1,"B",exact(LOW),exact(LOW))
        self.assertFalse(self.run_effect(g,1,p=p,q=q));self.assertEqual(g.a.used,ZERO)
    def test_no_refund(self):
        g=self.make();self.assertFalse(self.run_effect(g,deliver=lambda:False))
        self.assertEqual(g.a.used,STEP);self.assertTrue(g.sealed)
    def test_exception(self):
        def error():raise RuntimeError("virtual")
        g=self.make();self.assertFalse(self.run_effect(g,deliver=error));self.assertTrue(g.sealed)
    def test_missing_post_delivered(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_a=lambda:None));self.assertTrue(g.sealed)
        self.assertFalse(self.run_effect(g,1))
    def test_post_high_latches(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_b=lambda:Readback(ticket(),0,"B",exact(HIGH))))
        self.assertTrue(g.sealed)
    def test_post_origin_wrong(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_b=lambda:Readback(ticket(),0,"A",exact(LOW))))
        self.assertTrue(g.sealed)
    def test_post_stale(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_b=lambda:Readback(ticket(),-1,"B",exact(LOW))))
        self.assertTrue(g.sealed)
    def test_post_disjoint(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_b=lambda:Readback(ticket(),0,"B",exact(STEP))))
        self.assertTrue(g.sealed)
    def test_bounded_cumulative(self):
        g=self.make();self.assertTrue(self.run_effect(g,read_b=lambda:Readback(ticket(),0,"B",Interval(ZERO,STEP))))
        self.assertFalse(g.sealed)
    def test_minimum_limits(self):
        r=minimum()
        for rule,x in r.items():
            self.assertEqual(x["accepted"],x["theoretical_max"]);self.assertFalse(x["cumulative_violation"])
        self.assertEqual(r["low_typed"]["accepted"],32);self.assertEqual(r["low_fixed"]["accepted"],16)
    def test_fault_calibration(self):
        r=measurement(4)
        for side in ("a_under","b_under"):self.assertEqual(r[side+"_fixed"]["effects_delivered"],0)
        self.assertEqual(r["both_under_fixed"]["cumulative_violations"],4)
        self.assertEqual(r["late_excursion_fixed"]["post_latched_episodes"],4)
    def test_dependencies(self):
        r=dependencies();self.assertTrue(r["declared_disjoint"]["declared_redundancy"])
        self.assertFalse(r["actual_python_shared_host"]["declared_redundancy"])
        self.assertFalse(r["unknown_coupling"]["declared_redundancy"])
        self.assertTrue(all(not x["real_independence_verified"] for x in r.values()))
    def test_port(self):
        g=self.make();a=ticket()
        p=bind_terminal(g,a,prospect_a=lambda t:Prospect(a,t,"A",exact(ZERO),exact(LOW)),
            prospect_b=lambda t:Prospect(a,t,"B",exact(ZERO),exact(LOW)),deliver=lambda t:True,
            read_a=lambda t:Readback(a,t,"A",exact(LOW)),read_b=lambda t:Readback(a,t,"B",exact(LOW)))
        self.assertFalse(hasattr(p,"reserve"));self.assertTrue(p.request(a,0));self.assertFalse(p.request(a,0))
