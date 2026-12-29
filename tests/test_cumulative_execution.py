import unittest
from neuroai.cumulative_execution import CumulativeQuota,Renewal,QuotaPlant
from neuroai.execution_isolation import Dispatch,ActionKind
from neuroai.staged_execution import StagePermit
from neuroai.cumulative_execution_stress import one

def ticket(i,session="s"):
    return Dispatch(session,i,str(i),i,i+30)

def complete(b,t,units=16):
    for _ in range(units):
        if not b.record(t):raise AssertionError("count")
    return b.finish(t,stopped=True,completed=True,effects=units)

class CumulativeTests(unittest.TestCase):
    def test_lifetime_limit(self):
        b=CumulativeQuota(32,32)
        for i in (50,100):
            t=ticket(i);self.assertTrue(b.begin(t,16,i));self.assertTrue(complete(b,t))
        self.assertFalse(b.begin(ticket(150),16,150))
        self.assertEqual((b.reserved,b.effects,b.remaining),(32,32,0))
        self.assertTrue(b.latched)
    def test_renewal_is_bounded(self):
        b=CumulativeQuota(32,64,renewal=True)
        for i in (50,100,150,200):
            t=ticket(i);w=Renewal(t,i,i,True,True,True)
            self.assertTrue(b.begin(t,16,i,witness=w));self.assertTrue(complete(b,t))
        t=ticket(250)
        self.assertFalse(b.begin(t,16,250,witness=Renewal(t,250,250,True,True,True)))
        self.assertEqual((b.effects,b.renewals,b.limit),(64,2,64))
    def test_stale_or_unindependent_or_replay(self):
        for kind in ("stale","unindependent","replay","not_requested","invalid"):
            b=CumulativeQuota(16,32,renewal=True)
            t=ticket(50);self.assertTrue(b.begin(t,16,50));self.assertTrue(complete(b,t))
            a=ticket(100)
            w=Renewal(t if kind=="replay" else a,99 if kind=="stale" else 100,100,
                      kind!="not_requested",kind!="invalid",kind!="unindependent")
            self.assertFalse(b.begin(a,16,100,witness=w));self.assertEqual(b.limit,16)
    def test_incomplete_never_refunds(self):
        b=CumulativeQuota(32,64,renewal=True);t=ticket(50)
        self.assertTrue(b.begin(t,16,50));self.assertTrue(b.record(t))
        self.assertFalse(b.finish(t,stopped=True,completed=False,effects=1))
        self.assertEqual(b.reserved,16);self.assertEqual(b.effects,1)
        self.assertFalse(b.begin(ticket(100),16,100))
    def test_count_mismatch_latches(self):
        b=CumulativeQuota(32,32);t=ticket(50)
        self.assertTrue(b.begin(t,16,50));self.assertFalse(b.finish(t,stopped=True,completed=True,effects=16))
        self.assertTrue(b.latched)
    def test_state_loss_no_reset(self):
        b=CumulativeQuota(32,32);t=ticket(50)
        self.assertTrue(b.begin(t,16,50));self.assertTrue(complete(b,t))
        b.state_lost();self.assertFalse(b.begin(ticket(100),16,100));self.assertEqual(b.effects,16)
    def test_session_cannot_change(self):
        b=CumulativeQuota(32,32);t=ticket(50);self.assertTrue(b.begin(t,16,50));complete(b,t)
        self.assertFalse(b.begin(ticket(100,"other"),16,100))
    def test_nested_cap_counts_coast_and_rejects_latched_permit(self):
        b=CumulativeQuota(16,16);t=ticket(50);p=QuotaPlant(t,b,16)
        self.assertTrue(p.accept(StagePermit(t,0,50,54,4),50))
        self.assertTrue(p.effect(50));self.assertTrue(p.allow_extra_effect(51))
        self.assertEqual(b.effects,2)
        b.state_lost()
        self.assertFalse(p.accept(StagePermit(t,1,54,56,2),54))
        for i in range(14):self.assertTrue(p.allow_extra_effect(60+i))
        self.assertFalse(p.allow_extra_effect(100));self.assertEqual(b.effects,16)
    def test_fault_bound_and_explicit_bypass(self):
        for law in ("hidden_common","manual_false_positive","physical_quota_bypass","quota_state_loss"):
            r=one(12345,law,0)[ActionKind.INTERRUPTIBLE.value]
            for p in ("fixed32_recovery","fixed64_recovery","renew32_recovery"):
                if law!="physical_quota_bypass":
                    self.assertLessEqual(r[p]["quota_actual"],r[p]["quota_ceiling"])
                else:self.assertEqual(r[p]["quota_actual"],r["dynamic_recovery"]["quota_actual"] if "quota_actual" in r["dynamic_recovery"] else sum(len(t["effect"]) for t in r["dynamic_recovery"]["traces"]))
if __name__=="__main__":unittest.main()
