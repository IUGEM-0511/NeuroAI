import unittest
from dataclasses import replace
from neuroai.execution_isolation import *
from neuroai.path_coverage import ObservationPath
from neuroai.execution_isolation_stress import parents,simulate,DURATION,profile_parent,ActionKind

def paths():
    return tuple(ObservationPath(n,(n+":physical",n+":clock"),(n+":physical",n+":clock")) for n in ("parent","stop","feedback"))
def setup(age=0,kind=ActionKind.REVERSIBLE,duration=4):
    c=Contract(paths(),3,age,2)
    a=Action(kind,duration,8,True)
    t=Dispatch("s",1,"token",10,30)
    g=ExecutionIsolation(c)
    assert g.start(t,a,10,parent_accepted=True)
    return g,t
def step(g,t,now,held=True,valid=True,stopped=False,restored=False,sample=True,parent=False):
    return g.tick(now,sample=Readback(t,now,now,held,valid) if sample else None,
                  feedback=Feedback(t,now,stopped,restored,True),parent_revoked=parent)

class ExecutionTests(unittest.TestCase):
    def test_contract_and_irreversible(self):
        p=paths();a=Action(ActionKind.REVERSIBLE,4,8,True);t=Dispatch("s",1,"n",10,30)
        self.assertEqual(Contract(p,3,1,2).exposure_bound(),7)
        for c in (Contract(p,12,0,2),Contract((replace(p[0],known=False),*p[1:]),3,0,2),
                  Contract((p[0],p[1],replace(p[2],domains=p[0].domains,exercised=p[0].domains)),3,0,2)):
            g=ExecutionIsolation(c);self.assertFalse(g.start(t,a,10,parent_accepted=True))
        g=ExecutionIsolation(Contract(p,3,0,2))
        self.assertFalse(g.start(t,replace(a,kind=ActionKind.IRREVERSIBLE),10,parent_accepted=True))
        self.assertFalse(g.start(t,a,10,parent_accepted=False))
        self.assertTrue(g.latched)

    def test_active_cancel_and_verified_restore_only(self):
        g,t=setup()
        self.assertEqual(step(g,t,10,stopped=True),"advance")
        self.assertEqual(step(g,t,11,held=False),"brake")
        self.assertTrue(g.latched)
        self.assertEqual(step(g,t,12),"brake")
        self.assertEqual(step(g,t,13,stopped=True),"restore")
        self.assertEqual(step(g,t,14,stopped=True,restored=True),"none")
        self.assertEqual(g.state,"rolled_back")
        self.assertFalse(g.start(replace(t,frame=2,issued=15),g.action,15,parent_accepted=True))

    def test_interruptible_does_not_restore(self):
        g,t=setup(kind=ActionKind.INTERRUPTIBLE)
        self.assertEqual(step(g,t,10,stopped=True),"advance")
        self.assertEqual(step(g,t,11,parent=True),"brake")
        self.assertEqual(step(g,t,12,stopped=True),"none")
        self.assertEqual(g.state,"halted")

    def test_loss_bound_and_replay(self):
        g,t=setup(age=1)
        self.assertEqual(step(g,t,10,stopped=True),"advance")
        self.assertEqual(step(g,t,11,sample=False),"advance")
        self.assertEqual(step(g,t,12,sample=False),"brake")
        self.assertEqual(g.observation,Observation.UNKNOWN)
        g,t=setup(age=1)
        self.assertEqual(step(g,t,10,stopped=True),"advance")
        old=Readback(t,10,10,True,True)
        self.assertEqual(g.tick(11,sample=old,feedback=Feedback(t,11,False,False,True)),"brake")
        g,t=setup(age=1)
        self.assertEqual(g.tick(10,sample=Readback(t,9,9,True,True),feedback=Feedback(t,10,True,False,True)),"brake")

    def test_brake_and_restore_ack_fail_closed(self):
        g,t=setup()
        step(g,t,10,stopped=True);step(g,t,11,held=False)
        for now in (12,13,14):self.assertEqual(step(g,t,now),"brake")
        self.assertEqual(g.state,"fault")
        g,t=setup();step(g,t,10,stopped=True);step(g,t,11,held=False)
        self.assertEqual(step(g,t,12,stopped=True),"restore")
        step(g,t,13,stopped=True);step(g,t,14,stopped=True)
        self.assertEqual(g.state,"fault")

    def test_normal_completion_and_no_reuse(self):
        g,t=setup()
        for now in range(10,14):self.assertEqual(step(g,t,now,stopped=now==10),"advance")
        self.assertEqual(step(g,t,14,stopped=True),"none")
        self.assertEqual(g.state,"completed")
        self.assertFalse(g.start(t,g.action,15,parent_accepted=True))

    def test_wrong_clock_and_wrong_feedback(self):
        g,t=setup()
        self.assertEqual(step(g,t,11,stopped=True),"brake");self.assertEqual(g.state,"fault")
        g,t=setup()
        self.assertEqual(g.tick(10,sample=Readback(t,10,10,True,True),feedback=Feedback(replace(t,frame=2),10,True,False,True)),"brake")

    def test_simulated_effect_not_erased_by_rollback(self):
        parent={"emissions":[500],"local_latch":None}
        a=simulate(123,"ideal",503,ActionKind.REVERSIBLE,"legacy_recovery",parent)
        b=simulate(123,"ideal",503,ActionKind.REVERSIBLE,"bounded_recovery",parent)
        self.assertGreater(b["post_units"],0);self.assertLess(b["post_units"],a["post_units"])
        self.assertEqual(b["retained_post_units"],0);self.assertEqual(b["rollbacks"],1)
        c=simulate(123,"ideal",503,ActionKind.INTERRUPTIBLE,"bounded_recovery",parent)
        self.assertEqual(c["retained_post_units"],c["post_units"])
        d=simulate(123,"ideal",503,ActionKind.IRREVERSIBLE,"bounded_recovery",parent)
        self.assertEqual(d["starts"],0)
    def test_hidden_failure_not_detected_by_positive_readback(self):
        pp=parents(123,"hidden_common",503)
        a=simulate(123,"hidden_common",503,ActionKind.REVERSIBLE,"bounded_recovery",pp["covered_recovered"])
        self.assertGreater(a["post_units"],0)
        self.assertGreater(a["post_budget_exceed"] if "post_budget_exceed" in a else a["max_action_post_units"],8)

if __name__=="__main__":unittest.main()
