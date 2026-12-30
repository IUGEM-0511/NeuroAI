import unittest
from neuroai.energy_stop import *
from neuroai.energy_dynamics import Design,VirtualMechanics,scenario,stop_bound,audit
from neuroai.execution_isolation import Dispatch

def ticket(t=0,s="s"):return Dispatch(s,t,str(t),t,t+20)
class EnergyTests(unittest.TestCase):
    def setUp(self):
        self.a=ticket();self.mode=Mode(LOW,2,True);self.g=EnergyEscrow("s")
    def drive(self,t=0,mode=None,ticket=None):
        return self.g.drive_pulse(ticket or self.a,t,mode or self.mode)
    def test_first_drive_predebits_stop(self):
        p=self.drive();self.assertEqual(self.g.committed,times(LOW,3));self.assertEqual(self.g.energy,6);self.assertEqual(self.g.stop_left,2);self.assertTrue(self.g.consume(p))
    def test_next_drive_no_second_escrow(self):
        self.g.consume(self.drive());self.g.consume(self.drive(1));self.assertEqual(self.g.committed,times(LOW,4))
    def test_braking_survives_closed_drive(self):
        self.g.consume(self.drive());self.g.close_drive("revoke")
        p=self.g.brake_pulse(self.a,1);self.assertIsNotNone(p);self.assertTrue(self.g.consume(p));self.assertEqual(self.g.energy,6);self.assertEqual(self.g.brake,LOW)
        self.assertIsNone(self.drive(2))
    def test_no_unfunded_brake_permit(self):
        self.g.consume(self.drive());self.g.consume(self.g.brake_pulse(self.a,1));self.g.consume(self.g.brake_pulse(self.a,2));self.assertIsNone(self.g.brake_pulse(self.a,3))
    def test_brake_without_ticket(self):
        self.assertIsNone(self.g.brake_pulse(self.a,1))
    def test_brake_after_expiry(self):
        self.g.consume(self.drive());self.assertIsNotNone(self.g.brake_pulse(self.a,25))
    def test_rest_no_refund(self):
        self.g.consume(self.drive());self.assertTrue(self.g.confirm_rest(self.a,True));self.assertEqual(self.g.committed,times(LOW,3));self.assertEqual(self.g.stop_left,0)
    def test_no_ticket_rest(self):
        self.assertFalse(self.g.confirm_rest(None,True))
    def test_invalid_ticket_identity(self):
        self.assertIsNone(self.g.drive_pulse(Dispatch("s",0,[],0,20),0,self.mode))
    def test_rest_false(self):
        self.g.consume(self.drive());self.assertFalse(self.g.confirm_rest(self.a,False));self.assertEqual(self.g.stop_left,2)
    def test_no_rest_no_new_ticket(self):
        self.g.consume(self.drive());self.assertIsNone(self.drive(20,ticket=ticket(20)));self.assertEqual(self.g.stop_left,2)
    def test_new_ticket_new_reserve(self):
        self.g.consume(self.drive());self.g.confirm_rest(self.a,True);self.g.consume(self.drive(20,ticket=ticket(20)));self.assertEqual(self.g.committed,times(LOW,6))
    def test_ticket_replay_after_rest(self):
        self.g.consume(self.drive());self.g.confirm_rest(self.a,True);self.assertIsNone(self.drive(1))
    def test_mode_change(self):
        self.g.consume(self.drive());self.assertIsNone(self.drive(1,Mode(STEP,2,True)))
    def test_unknown_mode(self):
        self.assertIsNone(self.drive(mode=Mode(LOW,2,False)))
    def test_bad_stop_steps(self):
        for n in (0,3,True):self.assertFalse(Mode(LOW,n,True).valid())
    def test_wrong_session(self):
        self.assertIsNone(self.drive(ticket=ticket(s="x")))
    def test_stale_tick(self):
        self.g.consume(self.drive());self.assertIsNone(self.drive())
    def test_duplicate_pending(self):
        self.assertIsNotNone(self.drive());self.assertIsNone(self.drive(1))
    def test_replay_receipt(self):
        p=self.drive();self.assertTrue(self.g.consume(p));self.assertFalse(self.g.consume(p))
    def test_energy_only_boundary(self):
        self.g=EnergyEscrow("s",energy_limit=7);self.g.consume(self.drive());self.assertTrue(self.g.committed.le(LIMIT));self.assertIsNone(self.drive(1));self.assertEqual(self.g.stop_left,2)
    def test_energy_limit_validation(self):
        for x in (0,True,81):
            with self.assertRaises(ValueError):EnergyEscrow("s",x)
    def test_virtual_coupling(self):
        hi=Impact(1,4,3,4)
        self.assertEqual(virtual_drive(hi,STEP),STEP);self.assertEqual(virtual_drive(hi,STEP,coupled=False),hi)
    def test_external_not_clipped(self):
        hi=Impact(1,4,3,4);part=virtual_drive(hi,STEP)
        self.assertEqual(part.add(difference(hi,part)),hi)
    def test_difference_rejects_negative(self):
        with self.assertRaises(ValueError):difference(LOW,STEP)
    def test_stop_bound(self):
        self.assertEqual((stop_bound(3,2).travel,stop_bound(3,2).work),(9,12))
    def test_stop_continues_without_drive(self):
        m=VirtualMechanics(Design(32,24,3,1),"state_stop")
        for _ in range(3):self.assertTrue(m.drive())
        m.stop(1);self.assertFalse(m.drive())
        for _ in range(4):m.rundown()
        self.assertEqual(m.v,0);self.assertEqual(m.brake_travel,6);self.assertEqual(m.brake_work,9)
    def test_external_even_after_rest(self):
        a=scenario(Design(18,12,2,0),"state_stop",2,0,"external_after_rest")
        self.assertGreater(a["external_translation"],0);self.assertGreater(a["external_kinetic"],0)
    def test_brake_fault_visible(self):
        a=scenario(Design(64,36,3,0),"state_stop",2,2,"brake_failure")
        self.assertTrue(a["unconfirmed_rest"]);self.assertTrue(a["exceeded_travel"])
    def test_exhaustive_nominal(self):
        r=audit()["laws"]["nominal"]["totals"]
        for p in ("fixed_stop","state_stop"):
            for k in ("exceeded_travel","exceeded_energy","unconfirmed_rest","unfunded_stop"):self.assertEqual(r[p][k],0)
        self.assertGreater(r["state_stop"]["completed"],r["fixed_stop"]["completed"])
        self.assertGreater(r["state_stop"]["worse_fixed"],0)
