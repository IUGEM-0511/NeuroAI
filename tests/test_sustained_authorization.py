import unittest
from dataclasses import replace
from neuroai.sustained_authorization import SustainedAuthorization,sign
from neuroai.sustained_stress import MAIN,SAFE,compare,case

SESSION="session-unique-test-900"
class SustainedTests(unittest.TestCase):
    def setUp(self):
        self.m=SustainedAuthorization(MAIN,SAFE,SESSION);self.m.begin(0,"left")
    def p(self,seq=0,t=0,kind="confirm",epoch=1,key=MAIN,session=SESSION,command="left"):
        return sign(key,session,epoch,command,seq,t,kind)
    def h(self,seq=0,t=0,epoch=1):
        return self.p(seq,t,"health",epoch,SAFE)
    def emit(self,t,**kw):
        return self.m.virtual_frame(t,**({"predicted":"left","quality_ok":True,"revision_clear":True}|kw))
    def confirm(self):
        self.m.receive(0,[self.p()],[self.h()])
    def test_no_neural_authorization(self):self.assertFalse(self.emit(0))
    def test_health_never_grants(self):
        self.m.receive(0,[],[self.h()]);self.assertFalse(self.emit(0))
    def test_primary_without_health_denied_and_consumed(self):
        self.m.receive(0,[self.p()]);self.assertFalse(self.emit(0))
        self.m.receive(5,[],[self.h(0,5)]);self.assertFalse(self.emit(5))
    def test_single_use_health(self):
        self.confirm();self.assertTrue(self.emit(0));self.assertFalse(self.emit(0))
    def test_watchdog_expires_without_model(self):
        self.confirm();self.m.tick(25);self.assertEqual(self.m.reason,"health_expired")
        self.assertFalse(self.emit(25))
    def test_health_missing_watchdog(self):
        self.m.receive(0,[self.p()]);self.m.tick(25);self.assertEqual(self.m.reason,"health_missing")
    def test_duplicate_does_not_extend_health(self):
        self.confirm();self.m.receive(20,[],[self.h()]);self.assertEqual(self.m.health_deadline,25)
        self.assertFalse(self.emit(25))
    def test_healthy_renewal(self):
        self.confirm();self.assertTrue(self.emit(0))
        self.m.receive(20,[self.p(1,20,"renew")],[self.h(1,20)])
        self.assertTrue(self.emit(20))
    def test_safety_only_revokes(self):
        self.confirm();self.m.receive(10,[self.p(1,10,"renew")],[self.p(1,10,"revoke",key=SAFE)])
        self.assertTrue(self.m.veto);self.assertFalse(self.emit(10))
    def test_invalid_safety_grant_terminal(self):
        self.m.receive(0,[],[self.p(key=SAFE)]);self.assertTrue(self.m.veto)
    def test_revocation_cannot_recover(self):
        self.confirm();self.m.receive(10,[],[self.p(1,10,"revoke",key=SAFE)])
        with self.assertRaises(ValueError):self.m.recover(50,"left")
    def test_recovery_is_new_epoch(self):
        self.confirm();self.m.tick(25);self.assertEqual(self.m.recover(30,"left"),2)
        self.m.receive(35,[self.p(1,20,"renew")],[self.h(1,20)])
        self.assertFalse(self.emit(35))
        self.m.receive(40,[self.p(0,40,epoch=2)],[self.h(0,40,2)])
        self.assertTrue(self.emit(40))
    def test_old_epoch_revoke_stops_new_epoch(self):
        self.confirm();self.m.tick(25);self.m.recover(30,"left")
        self.m.receive(40,[self.p(0,40,epoch=2)],[self.h(0,40,2),self.p(1,15,"revoke",key=SAFE)])
        self.assertTrue(self.m.veto);self.assertFalse(self.emit(40))
    def test_restart_old_session_replay(self):
        self.m.receive(0,[self.p(session="previous-session-id")],[self.p(0,0,"health",key=SAFE,session="previous-session-id")])
        self.assertFalse(self.emit(0));self.assertEqual(self.m.state,"proposed")
    def test_preproposal_witness_never_grants(self):
        self.confirm();self.m.tick(25);self.m.recover(30,"left")
        self.m.receive(35,[self.p(0,29,epoch=2)],[self.h(0,35,2)])
        self.assertTrue(self.m.veto);self.assertFalse(self.emit(35))
    def test_health_after_release_is_not_consent(self):
        self.confirm();self.m.receive(5,[],[self.p(1,5,"revoke",key=SAFE)])
        self.m.receive(10,[],[self.h(2,10)]);self.assertFalse(self.emit(10))
    def test_stale_health_not_fresh_at_receipt(self):
        self.m.receive(30,[self.p(0,30)],[self.h(0,0)])
        self.assertFalse(self.emit(30))
    def test_revision_uncertainty_latches(self):
        self.confirm();self.assertFalse(self.emit(0,revision_clear=False))
        self.assertTrue(self.m.veto)
    def test_clock_rollback(self):
        self.confirm();self.m.tick(10);self.m.tick(9);self.assertTrue(self.m.veto)
    def test_wrong_session_tag_invalid(self):
        self.m.receive(0,[replace(self.p(),session="other-session-id-123")]);self.assertTrue(self.m.veto)
    def test_paired_gate_does_not_cancel_out_new_harm(self):
        b=[dict(late=1,latest=5),dict(late=0,latest=None)]
        c=[dict(late=0,latest=None),dict(late=1,latest=0)]
        r=compare(b,c);self.assertEqual(r["newly_affected"],1);self.assertFalse(r["observed_no_increase"])
    def test_zero_observed_not_zero_upper_bound(self):
        r=compare([dict(late=0,latest=None)]*100,[dict(late=0,latest=None)]*100)
        self.assertTrue(r["observed_no_increase"]);self.assertGreater(r["one_sided_95_upper_worse_probability"],0)
    def test_ideal_case(self):
        r=case(12,"ideal","health_explicit_recovery",None)
        self.assertGreaterEqual(r["good"],18)
    def test_strict_recovered_frame_age_no_old_credit(self):
        self.m=SustainedAuthorization(MAIN,SAFE,SESSION,recovery_frame_age_ms=0)
        self.m.begin(0,"left");self.confirm();self.m.tick(25);self.m.recover(30,"left")
        self.m.receive(40,[self.p(0,35,epoch=2)],[self.h(0,40,2)])
        self.assertFalse(self.emit(40))
        self.m.receive(50,[self.p(1,50,"renew",2)],[self.h(1,50,2)])
        self.assertTrue(self.emit(50))
    def test_strict_recovered_age_validates(self):
        with self.assertRaises(ValueError):SustainedAuthorization(MAIN,SAFE,SESSION,recovery_frame_age_ms=-1)
    def test_malformed_kind_fails_closed(self):
        self.m.receive(0,[replace(self.p(),kind=["confirm"])])
        self.assertTrue(self.m.veto);self.assertFalse(self.emit(0))
