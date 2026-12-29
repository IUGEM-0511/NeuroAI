import unittest
from neuroai.execution_isolation import ActionKind,Dispatch
from neuroai.minimal_execution import ActionPlan,MinimalQuota,MinimalPlant,Ledger,ExtraWitness,charge
from neuroai.minimal_execution_stress import one,demand
from neuroai.staged_execution import StagePermit

def plan(i,units=8,kind=ActionKind.INTERRUPTIBLE,elevated=False,session="s"):
    return ActionPlan(Dispatch(session,i,str(i),i,i+units+2),kind,units,elevated)

def finish(q,p):
    for _ in range(p.units):
        if not q.record(p.ticket):raise AssertionError("record")
    return q.finish(p.ticket,True,True,p.units)

class MinimalTests(unittest.TestCase):
    def test_exact_no_refund_and_padded(self):
        for padded,n in ((False,4),(True,2)):
            q=MinimalQuota(3,padded=padded)
            for i in range(n):
                p=plan(50+i*50);self.assertTrue(q.start(p));self.assertTrue(finish(q,p))
            self.assertEqual(q.books[0].reserved,32)
            self.assertFalse(q.start(plan(300)));self.assertTrue(q.latched)
    def test_declared_impact(self):
        p=plan(50,8,elevated=True);self.assertEqual(charge(p,False,True),(16,2))
        q=MinimalQuota(3,tiered=True)
        for i in (50,100):
            p=plan(i,8,elevated=True);self.assertTrue(q.start(p));self.assertTrue(finish(q,p))
        self.assertEqual((q.books[0].count,q.books[0].reserved),(32,32))
        self.assertFalse(q.start(plan(150,8,elevated=True)))
        self.assertIsNone(charge(plan(50,kind=ActionKind.IRREVERSIBLE)))
    def test_single_and_double_restore_disagreement(self):
        for n in (1,2):
            q=MinimalQuota(3);p=plan(50)
            self.assertTrue(q.start(p));finish(q,p)
            for j in range(n):q.books[j]=Ledger()
            self.assertFalse(q.start(plan(100)));self.assertTrue(q.latched)
    def test_all_stale_restore_is_counterexample(self):
        q=MinimalQuota(3);actual=0
        for i in range(5):
            q.books=[Ledger() for _ in range(3)]
            p=plan(50+i*50);self.assertTrue(q.start(p));self.assertTrue(finish(q,p));actual+=p.units
        self.assertEqual(actual,40) # observer audit, no claim of hard guarantee
    def test_count_omission_detected_immediately(self):
        q=MinimalQuota(3);p=plan(50)
        self.assertTrue(q.start(p));q.skips={0,1}
        self.assertTrue(q.record(p.ticket));self.assertTrue(q.latched)
        self.assertFalse(q.record(p.ticket))
    def test_missing_state_denies(self):
        q=MinimalQuota(3);p=plan(50)
        self.assertTrue(q.start(p));q.books[1].lose()
        self.assertFalse(q.record(p.ticket));self.assertTrue(q.latched)
    def test_wrong_session_replay_bad_plan(self):
        for p in (plan(50),plan(100,session="other"),plan(100,17),plan(100,kind=ActionKind.IRREVERSIBLE)):
            q=MinimalQuota(2);a=plan(50)
            self.assertTrue(q.start(a));finish(q,a)
            self.assertFalse(q.start(p));self.assertTrue(q.latched)
    def test_incomplete_does_not_refund(self):
        q=MinimalQuota(3);p=plan(50)
        self.assertTrue(q.start(p));self.assertTrue(q.record(p.ticket))
        self.assertFalse(q.finish(p.ticket,True,False,1))
        self.assertEqual(q.books[0].reserved,8);self.assertFalse(q.start(plan(100)))
    def test_witness_fresh_independent(self):
        for variant in ("missing","stale","wrong_plan","not_independent","not_requested","good"):
            q=MinimalQuota(3,require_extra=True)
            for i in (50,100):
                p=plan(i);self.assertTrue(q.start(p));finish(q,p)
            p=plan(150)
            w=None if variant=="missing" else ExtraWitness(plan(149) if variant=="wrong_plan" else p,
                149 if variant=="stale" else 150,150,variant!="not_requested",True,variant!="not_independent")
            self.assertEqual(q.start(p,witness=w),variant=="good")
    def test_no_oversized_stage(self):
        p=plan(50,4);q=MinimalQuota(3);plant=MinimalPlant(p,q)
        self.assertFalse(plant.accept(StagePermit(p.ticket,0,50,55,5),50))
        self.assertFalse(plant.accept(StagePermit(p.ticket,0,50,52,"2"),50))
        self.assertTrue(plant.accept(StagePermit(p.ticket,0,50,52,2),50))
        self.assertTrue(plant.effect(50));self.assertTrue(plant.effect(51))
        self.assertFalse(plant.effect(51))
    def test_fault_law(self):
        for law in ("hidden_common","one_stale_restore","two_stale_restore","all_stale_restore","all_physical_gates_bypass"):
            a=one(12345,law,0)[ActionKind.INTERRUPTIBLE.value]
            if law not in ("all_stale_restore","all_physical_gates_bypass"):
                self.assertLessEqual(a["anchor_exact32"]["actual"],32)
            else:self.assertGreater(a["anchor_exact32"]["actual"],32)
        for frame in range(50,1000,50):self.assertIn(demand(12345,frame),(4,8,12,16))
if __name__=="__main__":unittest.main()
