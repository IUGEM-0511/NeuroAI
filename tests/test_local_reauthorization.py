import unittest
from neuroai.async_authorization import LocalStop,answer,revoke
from neuroai.local_reauthorization import RearmWitness, LocalReauthorization
from neuroai.local_recovery_stress import replay,original_case,worse
P=b"p"*32
H=b"h"*32
S="independent-rearm-session"

class RearmTests(unittest.TestCase):
    def setUp(self):
        self.g=RearmWitness()
        self.prompt=self.g.arm(5000,S,2,"left")

    def observe(self,t,n,held,prompt=None,integrity=True):
        self.g.observe(t,n,prompt or self.prompt,held,integrity_ok=integrity)

    def test_stuck_high_never_confirms(self):
        for t in range(5001,5040,5):self.observe(t,t,True)
        self.assertFalse(self.g.allows(5040,self.prompt))
    def test_fresh_low_high(self):
        self.observe(5001,1,False)
        self.observe(5007,2,True)
        self.assertTrue(self.g.allows(5008,self.prompt))
    def test_short_low_not_enough(self):
        self.observe(5001,1,False);self.observe(5003,2,True)
        self.assertFalse(self.g.allows(5004,self.prompt))
    def test_release_latches_even_duplicate(self):
        self.observe(5001,1,False);self.observe(5007,2,True)
        self.observe(5008,2,False)
        self.assertTrue(self.g.latched)
        with self.assertRaises(ValueError):self.g.arm(5009,S,3,"left")
    def test_no_new_high_on_new_epoch(self):
        self.observe(5001,1,False);self.observe(5007,2,True)
        p=self.g.arm(5010,S,3,"left")
        self.observe(5011,3,True,p)
        self.assertFalse(self.g.allows(5012,p))
    def test_stale_prompt_ignored(self):
        self.observe(5001,1,False)
        p=self.g.arm(5002,S,3,"left")
        self.observe(5008,2,True,self.prompt)
        self.assertFalse(self.g.allows(5009,p))
    def test_wrong_session_arm_latches(self):
        with self.assertRaises(ValueError):self.g.arm(5002,"other",3,"left")
        self.assertTrue(self.g.latched)
    def test_duplicate_high_does_not_refresh(self):
        self.observe(5001,1,False);self.observe(5007,2,True)
        self.observe(5026,2,True)
        self.assertFalse(self.g.allows(5027,self.prompt))
    def test_unknown_latches(self):
        self.observe(5001,1,None)
        self.assertTrue(self.g.latched)
    def test_failed_self_check_veto(self):
        self.observe(5001,1,False,integrity=False)
        self.assertTrue(self.g.latched)
    def test_need_fresh_low_after_failed_short_attempt(self):
        self.observe(5001,1,False);self.observe(5003,2,True)
        self.observe(5011,3,True)
        self.assertFalse(self.g.allows(5012,self.prompt))
    def test_local_clock_stall_latches(self):
        self.observe(5001,1,False);self.observe(5001,2,False)
        self.assertTrue(self.g.latched)
    def test_local_clock_reversal_latches(self):
        self.observe(5001,1,False);self.g.tick(5000)
        self.assertTrue(self.g.latched)
    def test_waiting_timeout(self):
        for t in range(5001,5251,5):self.observe(t,t,True)
        self.assertFalse(self.g.tick(5250))
        self.assertEqual(self.g.reason,"rearm_no_fresh_confirmation")
    def test_sequence_causal_order(self):
        self.observe(5001,1,False);self.observe(5007,2,True)
        self.assertFalse(self.g.allows(5008,self.prompt,after_sequence=2))
        self.observe(5009,3,True)
        self.assertTrue(self.g.allows(5009,self.prompt,after_sequence=2))
    def test_sample_age(self):
        self.observe(5001,1,False);self.observe(5007,2,True)
        self.assertFalse(self.g.allows(5010,self.prompt,sample_age=2))
    def test_true_integrity_does_not_grant(self):
        self.observe(5001,1,True,integrity=True)
        self.assertFalse(self.g.allows(5002,self.prompt))

class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.stop=LocalStop()
        self.stop.observe(9000,1,True)
        self.rearm=RearmWitness()
        self.m=LocalReauthorization(P,H,S,self.stop,self.rearm,after_reply=True)
        self.m.begin(1000,"left")
        self.m.issue(1000,1)
        self.assertFalse(self.m.virtual_frame(1040,1,9002,predicted="left",quality_ok=True,revision_clear=True))
        self.m.recover(1041,"left",9003,rearm_now=19000)

    def confirm(self):
        self.rearm.observe(19001,1,self.m.prompt,False,integrity_ok=True)
        self.rearm.observe(19007,2,self.m.prompt,True,integrity_ok=True)
    def replies(self):
        c,h=self.m.issue(1050,2,rearm_now=19008)
        self.m.receive(1060,[answer(c,P,explicit_hold=True)],[answer(h,H)])
    def emit(self,**kw):
        return self.m.virtual_frame(1090,2,9004,predicted=kw.pop("predicted","left"),quality_ok=kw.pop("quality_ok",True),revision_clear=kw.pop("revision_clear",True),rearm_now=19010,**kw)

    def test_no_issue_before_independent_confirmation(self):
        self.assertEqual(self.m.issue(1050,2,rearm_now=19001),())
        self.assertFalse(self.emit())
    def test_post_reply_local_sample_required(self):
        self.confirm();self.replies()
        self.assertFalse(self.emit())
    def test_held_after_reply_allows(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,True,integrity_ok=True)
        self.assertTrue(self.emit());self.assertFalse(self.emit())
    def test_rearm_release_beats_remote(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,False,integrity_ok=True)
        self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_local_stop_beats_remote_and_rearm(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,True,integrity_ok=True)
        self.stop.observe(9004,2,False)
        self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_old_epoch_revoke_beats_new_local_confirmation(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,True,integrity_ok=True)
        self.m.receive(1061,health_revokes=[revoke(H,S,1,"left")])
        self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_uncertain_revision_while_waiting_is_terminal(self):
        self.assertFalse(self.emit(revision_clear=None));self.assertTrue(self.m.terminal)
    def test_wrong_prediction_consumes(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,True,integrity_ok=True)
        self.assertFalse(self.emit(predicted="right"));self.assertFalse(self.emit())
    def test_quality_false_consumes(self):
        self.confirm();self.replies()
        self.rearm.observe(19009,3,self.m.prompt,True,integrity_ok=True)
        self.assertFalse(self.emit(quality_ok=False));self.assertFalse(self.emit())
    def test_no_recovery_after_latched_rearm(self):
        self.rearm.observe(19001,1,self.m.prompt,None,integrity_ok=True)
        self.assertFalse(self.emit())
        with self.assertRaises(ValueError):self.m.recover(1091,"left",9005,rearm_now=19011)
    def test_old_remote_reply_does_not_authorize_new_frame(self):
        self.confirm()
        c,h=self.m.issue(1050,2,rearm_now=19008)
        self.assertFalse(self.emit())  # neither remote reply observed
        self.m.recover(1091,"left",9005,rearm_now=19011)
        self.m.receive(1092,[answer(c,P,explicit_hold=True)],[answer(h,H)])
        self.assertEqual(len(self.m.received),0)
    def test_first_epoch_unchanged(self):
        a=LocalStop();a.observe(500,1,True)
        m=LocalReauthorization(P,H,S,a,RearmWitness())
        m.begin(100,"left");c,h=m.issue(100,1);m.receive(112,[answer(c,P,explicit_hold=True)],[answer(h,H)])
        self.assertTrue(m.virtual_frame(140,1,505,predicted="left",quality_ok=True,revision_clear=True))

class ReplayTests(unittest.TestCase):
    def test_v91_replay_parity(self):
        for s in ("variable_delay","drop","late_old_epoch_reply","all_stop_paths_fault"):
            for pol in ("local_no_recovery","local_recovery"):
                self.assertEqual(original_case(12345,s,pol,655),replay(12345,s,pol,655))
    def test_stuck_high_recovery_does_not_add_normal_frames(self):
        a=replay(45,"rearm_stuck_high","local_no_recovery",None)
        b=replay(45,"rearm_stuck_high","local_edge_ordered",None)
        self.assertEqual(a["good"],b["good"])
    def test_silent_witness_does_not_add_normal_frames(self):
        a=replay(45,"rearm_sample_loss","local_no_recovery",None)
        b=replay(45,"rearm_sample_loss","local_edge_ordered",None)
        self.assertEqual(a["good"],b["good"])
    def test_worse_counts_late_time_not_just_frames(self):
        self.assertTrue(worse({"late":1,"latest":1},{"late":1,"latest":2}))

class CommonIsolationTests(unittest.TestCase):
    def test_both_missing_terminal(self):
        a=LocalStop();a.observe(1000,0,True)
        m=LocalReauthorization(P,H,S,a,RearmWitness(),isolate_common=True)
        m.begin(100,"left");m.issue(100,1)
        self.assertFalse(m.virtual_frame(140,1,1001,predicted="left",quality_ok=True,revision_clear=True))
        self.assertEqual(m.reason,"unresolved_joint_path_loss")
        with self.assertRaises(ValueError):m.recover(141,"left",1002,rearm_now=2000)
    def test_both_expired_terminal(self):
        a=LocalStop();a.observe(1000,0,True)
        m=LocalReauthorization(P,H,S,a,RearmWitness(),isolate_common=True)
        m.begin(100,"left");m.issue(100,1)
        self.assertFalse(m.tick(148));self.assertEqual(m.reason,"unresolved_joint_path_loss")
    def test_single_missing_recoverable_not_permission(self):
        a=LocalStop();a.observe(1000,0,True)
        m=LocalReauthorization(P,H,S,a,RearmWitness(),isolate_common=True)
        m.begin(100,"left");c,h=m.issue(100,1)
        m.receive(110,health=[answer(h,H)])
        self.assertFalse(m.virtual_frame(140,1,1001,predicted="left",quality_ok=True,revision_clear=True))
        self.assertEqual(m.recover(141,"left",1002,rearm_now=2000),2)
        self.assertEqual(m.issue(150,2,rearm_now=2001),())
    def test_all_false_without_outage_is_not_detectable(self):
        # Important counterexample: all authenticated witnesses lie and no
        # detectable link fault occurs. This is NOT an operational policy.
        r=replay(45,"all_false_without_outage","local_edge_isolated",550)
        self.assertGreater(r["late"],0)
    def test_joint_outage_abstains(self):
        a=replay(45,"common_outage","local_no_recovery",None)
        b=replay(45,"common_outage","local_edge_isolated",None)
        self.assertEqual(a["good"],b["good"])
