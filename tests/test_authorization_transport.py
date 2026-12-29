import unittest
from dataclasses import replace
from neuroai.authorization_transport import AuthorizationMonitor,signed
from neuroai.transport_stress import KEY,run

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.m=AuthorizationMonitor(KEY)
        self.m.begin(0,"left")
    def packet(self,seq=0,t=0,kind="confirm",epoch=1,command="left"):
        return signed(KEY,epoch,command,seq,t,kind)
    def emit(self,t,**kwargs):
        return self.m.virtual_frame(t,**({"predicted":"left","quality_ok":True,"revision_clear":True}|kwargs))
    def confirm(self):
        self.m.receive(0,[self.packet()])
    def test_model_cannot_grant(self):
        self.assertFalse(self.emit(0))
    def test_single_use(self):
        self.confirm()
        self.assertTrue(self.emit(0))
        self.assertFalse(self.emit(0))
    def test_renew_and_duplicate(self):
        self.confirm();self.assertTrue(self.emit(0))
        msg=self.packet(1,50,"renew")
        self.m.receive(50,[msg,msg]);self.assertTrue(self.emit(50))
        self.m.receive(100,[msg]);self.assertFalse(self.emit(100))
        self.assertEqual(self.m.deadline,200)
    def test_stale_confirm(self):
        self.m.receive(51,[self.packet()])
        self.assertEqual(self.m.reason,"stale");self.assertFalse(self.emit(51))
    def test_delayed_but_fresh(self):
        self.m.receive(50,[self.packet()]);self.assertTrue(self.emit(50))
        self.assertEqual(self.m.deadline,150)
    def test_expiry_without_eeg(self):
        self.confirm();self.m.tick(150)
        self.assertEqual(self.m.reason,"expiry")
        self.m.receive(150,[self.packet(1,150,"renew")])
        self.assertFalse(self.emit(150))
    def test_unconsumed_credit_expires(self):
        self.confirm();self.assertFalse(self.emit(51))
    def test_revocation_priority(self):
        self.confirm();self.m.receive(50,[self.packet(1,50,"renew"),self.packet(2,50,"revoke")])
        self.assertFalse(self.emit(50));self.assertEqual(self.m.reason,"revoked")
    def test_late_revocation(self):
        self.confirm()
        self.m.receive(50,[self.packet(1,50,"renew")])
        self.m.receive(100,[self.packet(0,1,"revoke")])
        self.assertFalse(self.emit(100))
    def test_reorder_gap(self):
        self.confirm()
        self.m.receive(100,[self.packet(2,100,"renew"),self.packet(1,50,"renew")])
        self.assertEqual(self.m.reason,"gap_or_reorder");self.assertFalse(self.emit(100))
    def test_reconnect_new_epoch(self):
        self.confirm();self.m.receive(50,[self.packet(1,50,"revoke")])
        e=self.m.begin(100,"left");self.assertEqual(e,2)
        self.m.receive(100,[self.packet(1,50,"renew")]);self.assertFalse(self.emit(100))
        self.m.receive(100,[self.packet(0,100,"confirm",epoch=2)])
        self.assertTrue(self.emit(100))
    def test_tamper(self):
        self.m.receive(0,[replace(self.packet(),tag="123")])
        self.assertFalse(self.emit(0));self.assertEqual(self.m.reason,"integrity")
    def test_binding(self):
        self.m.receive(0,[self.packet(command="right")]);self.assertFalse(self.emit(0))
    def test_future(self):
        self.m.receive(0,[self.packet(t=1)]);self.assertFalse(self.emit(0))
    def test_clock_rollback(self):
        self.confirm();self.m.tick(50);self.assertFalse(self.emit(49))
        self.assertEqual(self.m.reason,"clock")
    def test_prediction_disagreement_denies_credit(self):
        self.confirm();self.assertFalse(self.emit(0,predicted="right"));self.assertFalse(self.emit(0))
    def test_uncertain_revision_latches(self):
        self.confirm();self.assertFalse(self.emit(0,revision_clear=False))
        self.m.receive(50,[self.packet(1,50,"renew")]);self.assertFalse(self.emit(50))
    def test_simulation_faults(self):
        r=run(12)["scenarios"]
        self.assertEqual(r["ideal"]["single_50"]["normal_fraction"],1)
        self.assertEqual(r["ideal"]["single_50"]["post_release_frames"],0)
        self.assertEqual(r["revoke_lost"]["single_50"]["post_release_frames"],0)
        self.assertGreater(r["revoke_lost"]["lease_only"]["post_release_frames"],0)
        # Transit latency can still convey a previously signed heartbeat.
        self.assertGreater(r["delay_50"]["single_50"]["post_release_frames"],0)
        self.assertEqual(r["delay_150"]["single_50"]["normal_fraction"],0)
