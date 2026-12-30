import tempfile
import unittest
from pathlib import Path
from neuroai.irreversible_budget import HistoryRoot,EffectFuse,RootedQuota,FusedPlant
from neuroai.persistent_execution import MemoryJournal,FileJournal,State,entry
from neuroai.minimal_execution import ActionPlan
from neuroai.execution_isolation import Dispatch,ActionKind
from neuroai.staged_execution import StagePermit
def plan(frame=0,units=4,session="session"):
    return ActionPlan(Dispatch(session,frame,str(frame),frame,frame+units+2),ActionKind.INTERRUPTIBLE,units)
def complete(q,f,p,bypass=False):
    plant=FusedPlant(p,q,f,bypass_software=bypass)
    if not plant.accept(StagePermit(p.ticket,0,p.ticket.issued,p.ticket.issued+p.units,p.units),p.ticket.issued):return 0
    for t in range(p.ticket.issued,p.ticket.issued+p.units):
        if not plant.effect(t):break
    plant.finalize(actual_stopped=True,state="completed",effects=plant.total)
    return plant.total
class IndependentTests(unittest.TestCase):
    def setUp(self):
        self.store=MemoryJournal("session");self.h=HistoryRoot("session");self.f=EffectFuse("session")
        self.genesis=[list(z) for z in self.store.logs];self.q=self.boot()
    def boot(self):return RootedQuota(self.store,"session",self.h,self.f)
    def test_clean_restart(self):
        self.assertEqual(complete(self.q,self.f,plan()),4)
        q=self.boot();self.assertFalse(q.latched);self.assertEqual(q.state.count,4)
        self.assertEqual(complete(q,self.f,plan(10)),4);self.assertEqual(self.f.spent,8)
    def test_software_all_rollback_detected(self):
        complete(self.q,self.f,plan());self.store.logs=self.genesis
        q=self.boot();self.assertTrue(q.latched);self.assertTrue(self.f.sealed)
    def test_software_and_history_rollback(self):
        complete(self.q,self.f,plan());self.store.logs=self.genesis;self.h=HistoryRoot("session")
        self.assertTrue(self.boot().latched);self.assertTrue(self.f.sealed)
    def test_fuse_rollback(self):
        complete(self.q,self.f,plan());self.f=EffectFuse("session")
        self.assertTrue(self.boot().latched);self.assertTrue(self.h.sealed)
    def test_full_root_rollback_is_counterexample(self):
        complete(self.q,self.f,plan());self.store.logs=self.genesis
        self.f=EffectFuse("session");self.h=HistoryRoot("session")
        # Replaced BOTH trusted virtual roots is deliberately outside
        # the nonreset assumption; old and pristine states indistinguishable.
        q=self.boot();self.assertFalse(q.latched);self.assertEqual(self.f.spent,0)
    def test_missing_history_locks_surviving_fuse(self):
        self.h=None;self.assertTrue(self.boot().latched);self.assertTrue(self.f.sealed)
        self.h=HistoryRoot("session");self.store.logs=self.genesis
        self.assertTrue(self.boot().latched)
    def test_missing_fuse_locks_surviving_history(self):
        self.f=None;self.assertTrue(self.boot().latched);self.assertTrue(self.h.sealed)
        self.f=EffectFuse("session");self.store.logs=self.genesis
        self.assertTrue(self.boot().latched)
    def test_no_root(self):
        self.h=None;self.f=None;self.assertTrue(self.boot().latched)
    def test_denial_stays_after_restore(self):
        self.q.close("explicit denial");self.store.logs=self.genesis
        self.assertTrue(self.boot().latched)
    def test_active_restart_seals(self):
        self.assertTrue(self.q.start(plan()));self.assertTrue(self.boot().latched)
        self.assertTrue(self.f.sealed);self.assertTrue(self.h.sealed)
    def test_missing_receipt_burn_not_refunded(self):
        p=plan();plant=FusedPlant(p,self.q,self.f)
        self.assertTrue(plant.accept(StagePermit(p.ticket,0,0,4,4),0))
        self.h.acknowledge_burn=lambda f:False
        self.assertFalse(plant.effect(0));self.assertEqual(self.f.spent,1)
        self.assertTrue(self.f.sealed);self.assertEqual(plant.total,0)
    def test_partial_software_commit_before_burn(self):
        p=plan();plant=FusedPlant(p,self.q,self.f)
        self.assertTrue(plant.accept(StagePermit(p.ticket,0,0,4,4),0));self.store.skip={1}
        self.assertFalse(plant.effect(0));self.assertEqual(self.f.spent,0);self.assertTrue(self.h.sealed)
    def test_unacknowledged_charge_denied(self):
        p=plan();self.assertTrue(self.q.start(p));self.assertTrue(self.q.record(p.ticket))
        self.assertFalse(self.q.can_effect(p.ticket));self.assertTrue(self.f.sealed)
    def test_duplicate_effect_does_not_burn(self):
        p=plan();plant=FusedPlant(p,self.q,self.f)
        self.assertTrue(plant.accept(StagePermit(p.ticket,0,0,4,4),0))
        self.assertTrue(plant.effect(0));self.assertFalse(plant.effect(0));self.assertEqual(self.f.spent,1)
        self.assertTrue(plant.effect(1));self.assertEqual(self.f.spent,2)
    def test_no_permit_no_burn(self):
        p=plan();plant=FusedPlant(p,self.q,self.f)
        self.assertFalse(plant.effect(0));self.assertEqual(self.f.spent,0)
    def test_software_bypass_independent_bound(self):
        self.assertEqual(complete(self.q,self.f,plan(0,16),True),16)
        self.assertEqual(complete(self.q,self.f,plan(20,16),True),16)
        self.assertEqual(complete(self.q,self.f,plan(40,16),True),0)
        self.assertEqual(self.f.spent,32)
    def test_fuse_replay_and_session(self):
        p=plan();self.assertTrue(self.f.burn(p.ticket,0));self.assertFalse(self.f.burn(p.ticket,0))
        self.assertTrue(self.f.sealed);self.assertEqual(self.f.spent,1)
    def test_wrong_session(self):
        self.f=EffectFuse("different");self.assertTrue(self.boot().latched)
    def test_fuse_no_credit_after_reversal(self):
        p=plan();complete(self.q,self.f,p);self.assertEqual(self.f.remaining,28)
        self.assertEqual(self.boot().fuse.remaining,28)
    def test_invalid_extension(self):
        self.assertFalse(self.h.advance("wrong",{},State("session")));self.assertTrue(self.h.sealed)
    def test_nonmonotone_record(self):
        self.assertFalse(self.h.advance(self.h.head,entry([],State("session")),State("session")))
    def test_file_journals_real_rollback_with_retained_virtual_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/str(i) for i in range(3)]; FileJournal.provision(paths,"session")
            original=[p.read_bytes() for p in paths]
            with FileJournal(paths) as st:
                q=RootedQuota(st,"session",self.h,self.f)
                self.assertEqual(complete(q,self.f,plan()),4)
            for p,b in zip(paths,original):p.write_bytes(b)
            with FileJournal(paths) as st:self.assertTrue(RootedQuota(st,"session",self.h,self.f).latched)
            self.assertTrue(self.f.sealed)
if __name__=="__main__":unittest.main()
