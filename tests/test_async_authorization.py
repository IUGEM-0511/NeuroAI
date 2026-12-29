import unittest
from dataclasses import replace
from neuroai.async_authorization import AsyncAuthorization, LocalStop, answer, revoke, Reply
from neuroai.async_stress import case

P=b"p"*32
H=b"h"*32
SESSION="fresh-virtual-session-test"

class AsyncTests(unittest.TestCase):
    def setUp(self):
        self.local=LocalStop(20)
        self.local.observe(9000,0,True)
        self.m=AsyncAuthorization(P,H,SESSION,self.local,budget=48)
        self.m.begin(1000,"left")

    def challenge(self,now=1000,frame=1):
        c,h=self.m.issue(now,frame)
        return answer(c,P,explicit_hold=True),answer(h,H)

    def deliver(self,p,h,now=1020):
        self.m.receive(now,primary=[p],health=[h])

    def emit(self,now=1040,frame=1,local_now=9002,**kw):
        return self.m.virtual_frame(now,frame,local_now,predicted=kw.pop("predicted","left"),quality_ok=kw.pop("quality_ok",True),revision_clear=kw.pop("revision_clear",True),**kw)

    def test_independent_clock_offset(self):
        p,h=self.challenge();self.deliver(p,h)
        self.assertTrue(self.emit())
        self.assertFalse(self.emit())
    def test_delayed_reply_within_receiver_budget(self):
        p,h=self.challenge();self.deliver(p,h,1046)
        self.assertTrue(self.emit(1047))
    def test_deadline_exclusive(self):
        p,h=self.challenge();self.deliver(p,h,1048)
        self.assertFalse(self.emit(1048));self.assertEqual(self.m.reason,"expired_challenge")
    def test_duplicate_does_not_extend(self):
        p,h=self.challenge();self.deliver(p,h);self.deliver(p,h,1047)
        self.assertFalse(self.emit(1048))
    def test_health_not_permission(self):
        _,h=self.challenge();self.m.receive(1020,health=[h])
        self.assertFalse(self.emit());self.assertEqual(self.m.reason,"missing_evidence")
    def test_main_not_enough(self):
        p,_=self.challenge();self.m.receive(1020,primary=[p])
        self.assertFalse(self.emit())
    def test_explicit_hold_is_required(self):
        c,h=self.m.issue(1000,1)
        self.assertIsNone(answer(c,P,explicit_hold=False))
        self.assertIsNotNone(answer(h,H))
    def test_old_frame_ignored(self):
        p,h=self.challenge();self.deliver(p,h);self.assertTrue(self.emit())
        p2,h2=self.challenge(1050,2);self.m.receive(1060,[p],[h])
        self.assertFalse(self.emit(1090,2,local_now=9004))
    def test_old_epoch_ignored(self):
        p,h=self.challenge();self.assertFalse(self.emit())
        self.m.recover(1041,"left",9003)
        p2,h2=self.challenge(1050,2);self.m.receive(1060,[p],[h])
        self.assertFalse(self.emit(1090,2,local_now=9004))
    def test_recovered_frame_fresh_confirmation(self):
        self.challenge();self.assertFalse(self.emit())
        self.m.recover(1041,"left",9003);p,h=self.challenge(1050,2)
        self.assertEqual(p.challenge.kind,"confirm")
        self.deliver(p,h,1060);self.assertTrue(self.emit(1090,2,local_now=9004))
    def test_same_tick_revoke_precedence(self):
        p,h=self.challenge();r=revoke(H,SESSION,1,"left")
        self.m.receive(1020,[p],[h],health_revokes=[r])
        self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_old_epoch_revoke_terminal(self):
        self.challenge();self.assertFalse(self.emit())
        self.m.recover(1041,"left",9003);p,h=self.challenge(1050,2)
        self.m.receive(1060,[p],[h],primary_revokes=[revoke(P,SESSION,1,"left")])
        self.assertFalse(self.emit(1090,2,local_now=9004));self.assertTrue(self.m.terminal)
    def test_local_release_wins_both_network_paths(self):
        p,h=self.challenge();self.deliver(p,h)
        self.local.observe(9001,1,False)
        self.assertFalse(self.emit());self.assertTrue(self.m.terminal)
    def test_local_unknown_latched(self):
        self.local.observe(9001,1,None);self.local.observe(9002,2,True)
        self.assertFalse(self.local.allows(9003))
    def test_local_duplicate_low_stops(self):
        self.local.observe(9001,0,False)
        self.assertTrue(self.local.latched)
    def test_local_duplicate_high_no_extension(self):
        self.local.observe(9019,0,True)
        self.assertFalse(self.local.allows(9020))
    def test_local_timeout_cannot_recover(self):
        p,h=self.challenge();self.deliver(p,h)
        self.assertFalse(self.emit(local_now=9020))
        with self.assertRaises(ValueError):self.m.recover(1041,"left",9021)
    def test_local_clock_reversal_latches(self):
        self.local.tick(8999);self.assertTrue(self.local.latched)
    def test_receiving_clock_reversal(self):
        self.challenge();self.m.tick(999);self.assertTrue(self.m.terminal)
    def test_no_recovery_after_revision_uncertainty(self):
        p,h=self.challenge();self.deliver(p,h)
        self.assertFalse(self.emit(revision_clear=None))
        with self.assertRaises(ValueError):self.m.recover(1041,"left",9003)
    def test_wrong_prediction_consumes(self):
        p,h=self.challenge();self.deliver(p,h)
        self.assertFalse(self.emit(predicted="right"));self.assertFalse(self.emit())
    def test_quality_consumes(self):
        p,h=self.challenge();self.deliver(p,h)
        self.assertFalse(self.emit(quality_ok=False));self.assertFalse(self.emit())
    def test_forged_reply(self):
        p,h=self.challenge();self.deliver(replace(p,tag="1"*64),h)
        self.assertTrue(self.m.terminal)
    def test_invalid_unicode_tag(self):
        p,h=self.challenge();self.deliver(replace(p,tag="💥"*64),h)
        self.assertTrue(self.m.terminal)
    def test_cross_path_reply(self):
        p,h=self.challenge();self.m.receive(1020,primary=[h],health=[p])
        self.assertTrue(self.m.terminal)
    def test_old_session_reply_ignored(self):
        n=AsyncAuthorization(P,H,"different-virtual-session",self.local);n.begin(1000,"left")
        c,h=n.issue(1000,1);old=answer(c,P,explicit_hold=True)
        p,h=self.challenge();self.m.receive(1020,[old,p],[h]);self.assertTrue(self.emit())
    def test_nonce_collision_latches(self):
        m=AsyncAuthorization(P,H,"nonce-reuse-test-session",self.local,nonce_factory=lambda:"x"*32)
        m.begin(1000,"left");self.assertEqual(m.issue(1000,1),());self.assertTrue(m.terminal)
    def test_recovery_command_change_rejected(self):
        self.challenge();self.assertFalse(self.emit())
        with self.assertRaises(ValueError):self.m.recover(1041,"right",9003)
    def test_initial_gate_requires_sample(self):
        self.assertFalse(LocalStop().allows(2))
    def test_simulation_ideal_offsets(self):
        a=case(45,"offset_drift","local_recovery",None)
        self.assertGreater(a["good"],0);self.assertEqual(a["late"],0)
    def test_simulation_local_lost_sample(self):
        a=case(45,"local_sample_loss","local_recovery",None)
        self.assertIsNotNone(a["local_latch"]);self.assertLess(a["good"],a["intended"])
    def test_stalled_local_clock_new_sample(self):
        self.local.observe(9000,1,True)
        self.assertTrue(self.local.latched)
    def test_stalled_receiver_clock_new_frame(self):
        p,h=self.challenge();self.deliver(p,h,1000)
        self.assertTrue(self.emit(1000))
        self.assertEqual(self.m.issue(1000,2),())
        self.assertTrue(self.m.terminal)
