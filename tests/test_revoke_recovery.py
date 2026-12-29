import unittest
from neuroai.authorization_transport import signed
from neuroai.revoke_recovery import DualAuthorization
from neuroai.revoke_recovery_stress import MAIN,SAFE,run

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.m=DualAuthorization(MAIN,SAFE)
        self.m.begin(0,"left")
    def packet(self,seq=0,t=0,kind="confirm",epoch=1,key=MAIN,command="left"):
        return signed(key,epoch,command,seq,t,kind)
    def emit(self,t,revision=True):
        return self.m.virtual_frame(t,predicted="left",quality_ok=True,revision_clear=revision)
    def confirm(self):
        self.m.receive(0,[self.packet()])
    def test_safety_channel_wins(self):
        self.confirm();self.m.receive(50,[self.packet(1,50,"renew")],[self.packet(1,50,"revoke",key=SAFE)])
        self.assertFalse(self.emit(50));self.assertEqual(self.m.reason,"revoked")
    def test_safety_cannot_confirm(self):
        self.m.receive(0,[],[self.packet(key=SAFE)])
        self.assertFalse(self.emit(0));self.assertTrue(self.m.veto)
    def test_wrong_channel_key(self):
        self.m.receive(0,[],[self.packet(kind="revoke")])
        self.assertTrue(self.m.veto)
    def test_recovery_no_implicit_grant(self):
        self.confirm();self.m.receive(150)
        self.assertEqual(self.m.recover(150,"left"),2)
        self.assertFalse(self.emit(150))
        self.m.receive(175,[self.packet(0,175,epoch=2)])
        self.assertTrue(self.emit(175));self.assertFalse(self.emit(175))
    def test_stale_old_epoch_renew_rejected(self):
        self.confirm();self.m.receive(150);self.m.recover(150,"left")
        self.m.receive(155,[self.packet(1,100,"renew")])
        self.assertFalse(self.emit(155))
    def test_old_epoch_revoke_stops_recovery(self):
        self.confirm();self.m.receive(150);self.m.recover(150,"left")
        self.m.receive(175,[self.packet(0,175,epoch=2)],[self.packet(1,125,"revoke",key=SAFE)])
        self.assertTrue(self.m.veto);self.assertFalse(self.emit(175))
        with self.assertRaises(ValueError):self.m.recover(200,"left")
    def test_old_primary_revoke_stops_recovery(self):
        self.confirm();self.m.receive(150);self.m.recover(150,"left")
        self.m.receive(175,[self.packet(1,125,"revoke"),self.packet(0,175,epoch=2)])
        self.assertFalse(self.emit(175))
    def test_preproposal_confirmation(self):
        self.confirm();self.m.receive(150);self.m.recover(150,"left")
        self.m.receive(155,[self.packet(0,149,epoch=2)])
        self.assertEqual(self.m.reason,"preproposal_confirmation");self.assertFalse(self.emit(155))
    def test_no_recovery_after_revision(self):
        self.confirm();self.assertFalse(self.emit(0,False))
        with self.assertRaises(ValueError):self.m.recover(150,"left")
    def test_no_recovery_after_integrity(self):
        self.m.receive(0,[self.packet(key=SAFE)])
        with self.assertRaises(ValueError):self.m.recover(150,"left")
    def test_revoke_during_stopped(self):
        self.confirm();self.m.receive(150);self.m.receive(155,[],[self.packet(1,150,"revoke",key=SAFE)])
        with self.assertRaises(ValueError):self.m.recover(155,"left")
    def test_clock_rollback(self):
        self.confirm();self.m.receive(25);self.m.receive(24)
        self.assertTrue(self.m.veto)
    def test_binding(self):
        self.confirm();self.m.receive(20,[],[self.packet(1,20,"revoke",key=SAFE,command="right")])
        self.assertTrue(self.m.veto)
    def test_recover_different_command_fails(self):
        self.confirm();self.m.receive(150)
        with self.assertRaises(ValueError):self.m.recover(150,"right")
    def test_simulation(self):
        r=run(20)["scenarios"]
        self.assertEqual(r["ideal"]["dual_explicit_recovery"]["normal_fraction"],1)
        self.assertLess(r["main_50ms"]["dual_no_recovery"]["post_release_frames"],r["main_50ms"]["single_path"]["post_release_frames"])
        self.assertGreater(r["delay_both_revoke_lost"]["dual_no_recovery"]["post_release_frames"],0)

