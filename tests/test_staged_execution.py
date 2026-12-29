import unittest
from neuroai.execution_isolation import ActionKind, Contract, Dispatch, Readback
from neuroai.execution_isolation_stress import topology
from neuroai.staged_execution import StagedExecution,StageEscrow,StageApproval,StageFeedback,StagePermit,envelope
from neuroai.staged_execution_stress import one

class StageTests(unittest.TestCase):
    def setUp(self):
        self.t=Dispatch("s",10,"nonce",10,30)
        self.g=StagedExecution(Contract(topology("ideal"),3,0,2))
    def start(self,kind=ActionKind.REVERSIBLE):
        return self.g.start(self.t,kind,8,10,parent_accepted=True,snapshot_verified=True)
    def tick(self,now,stage,count,stopped,*,approved=False,held=True,sample=True,parent=False,valid=True,restored=False):
        return self.g.tick(now,sample=Readback(self.t,now,now,held,True) if sample else None,
            approval=StageApproval(self.t,stage+1,now,now,held,True) if approved else None,
            feedback=StageFeedback(self.t,now,stage,count,stopped,restored,valid),parent_revoked=parent)
    def test_budget_and_irreversible(self):
        self.assertEqual(envelope(ActionKind.INTERRUPTIBLE,True).segment,2)
        self.assertEqual(envelope(ActionKind.REVERSIBLE).segment,4)
        self.assertFalse(self.start(ActionKind.IRREVERSIBLE))
        self.assertTrue(self.g.latched)
    def test_contract_and_snapshot(self):
        g=StagedExecution(Contract(topology("ideal"),6,0,2))
        self.assertFalse(g.start(self.t,ActionKind.REVERSIBLE,8,10,parent_accepted=True,snapshot_verified=True))
        self.assertFalse(self.g.start(self.t,ActionKind.REVERSIBLE,8,10,parent_accepted=True))
    def test_escrow_bounded_coast_and_replay(self):
        plant=StageEscrow(self.t);grant=StagePermit(self.t,0,10,13,3)
        self.assertTrue(plant.accept(grant,10))
        self.assertFalse(plant.effect(9))
        # Unphysical pre-issued tick also fails closed; start fresh model.
        plant=StageEscrow(self.t);self.assertTrue(plant.accept(grant,10))
        self.assertTrue(plant.effect(10));self.assertFalse(plant.effect(10))
        plant.revoke();self.assertTrue(plant.effect(11));self.assertTrue(plant.effect(12))
        self.assertFalse(plant.effect(13));self.assertEqual(plant.total,3)
        self.assertFalse(plant.accept(StagePermit(self.t,1,13,15,2),13))
        self.assertFalse(plant.accept(grant,10))
    def test_stages_and_complete(self):
        self.assertTrue(self.start());plant=StageEscrow(self.t)
        for now in range(10,18):
            d=self.tick(now,plant.stage,plant.total,plant.stopped,approved=now in (10,14))
            self.assertEqual(d.command,"advance")
            if d.permit:self.assertTrue(plant.accept(d.permit,now))
            self.assertTrue(plant.effect(now))
        self.assertEqual(self.tick(18,1,8,True).command,"none")
        self.assertEqual(self.g.state,"completed")
    def test_wait_only_at_confirmed_stopped_boundary(self):
        self.g=StagedExecution(Contract(topology("ideal"),3,0,2),boundary_wait=1)
        self.assertTrue(self.start())
        self.assertEqual(self.tick(10,-1,0,True,sample=False).command,"none")
        self.assertEqual(self.tick(11,-1,0,True,approved=True).command,"advance")
        self.assertEqual(self.tick(12,0,1,False,sample=False).command,"brake")
        self.assertTrue(self.g.latched)
    def test_withdrawal_and_feedback_fault(self):
        self.assertTrue(self.start())
        self.assertEqual(self.tick(10,-1,0,True,approved=True).command,"advance")
        self.assertEqual(self.tick(11,0,1,False,held=False).command,"brake")
        for now in (12,13,14):self.assertEqual(self.tick(now,0,1,False,valid=False).command,"brake")
        self.assertEqual(self.g.state,"fault")
        self.assertFalse(self.start())
    def test_verified_rollback(self):
        self.assertTrue(self.start());self.tick(10,-1,0,True,approved=True)
        self.tick(11,0,1,False,parent=True)
        self.assertEqual(self.tick(12,0,2,True).command,"restore")
        self.assertEqual(self.tick(13,0,2,True,restored=True).command,"none")
        self.assertEqual(self.g.state,"rolled_back")
    def test_feedback_count_mismatch(self):
        self.assertTrue(self.start());self.tick(10,-1,0,True,approved=True)
        self.assertEqual(self.tick(11,0,0,False).command,"brake")
    def test_bound_stage_approval(self):
        self.assertTrue(self.start())
        d=self.g.tick(10,sample=Readback(self.t,10,10,True,True),approval=StageApproval(self.t,1,10,10,True,True),
            feedback=StageFeedback(self.t,10,-1,0,True,False,True))
        self.assertEqual(d.command,"brake")
    def test_offline_fault_laws(self):
        for law in ("ideal","brake_overrun","escrow_overrun","hidden_common"):
            a=one(1279,law,490)
            for p,row in a[ActionKind.IRREVERSIBLE.value].items():self.assertEqual(row["post_units"],0)
            for k in (ActionKind.REVERSIBLE,ActionKind.INTERRUPTIBLE):
                r=a[k.value]["dynamic_recovery"]
                self.assertLessEqual(r["retained_post_units"],r["post_units"])
                self.assertLessEqual(r["max_stage"],envelope(k).segment)
                if law!="escrow_overrun":self.assertEqual(r["stage_overruns"],0)

if __name__=="__main__":unittest.main()
