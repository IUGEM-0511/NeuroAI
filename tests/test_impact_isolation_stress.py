import unittest
from neuroai.impact_isolation_stress import evaluate,LAWS,NEW
from neuroai.execution_isolation import ActionKind
class ImpactStressTests(unittest.TestCase):
    def test_old_and_new_laws(self):
        self.assertEqual(len(LAWS),120);self.assertEqual(len(NEW),16)
    def test_prior_joint_stress(self):
        r=evaluate(4,1002,laws=("joint_all_roots_rollback","joint_all_gates_bypass"),kind_only=True)
        self.assertEqual(len(r["prior_failures"]),8)
        self.assertFalse(any(x["new_violation"] for x in r["prior_failures"]))
        self.assertFalse(r["operational_admission"])
    def test_final_common_counterexamples(self):
        r=evaluate(4,1010,laws=("full_physical_rollback","full_physical_bypass","all_digital_rollback",
            "all_digital_bypass","medium_bypass_meter_retained"),kind_only=True)
        for law in ("full_physical_rollback","full_physical_bypass"):
            self.assertGreater(r["laws"][law][ActionKind.INTERRUPTIBLE.value]["isolated_padded"]["impact_violations"],0)
        for law in ("all_digital_rollback","all_digital_bypass","medium_bypass_meter_retained"):
            self.assertEqual(r["laws"][law][ActionKind.INTERRUPTIBLE.value]["isolated_padded"]["impact_violations"],0)
    def test_irreversible_denied(self):
        r=evaluate(2,1010,laws=("ideal","full_physical_bypass"))
        for law in ("ideal","full_physical_bypass"):
            self.assertEqual(r["laws"][law][ActionKind.IRREVERSIBLE.value]["isolated_exact"]["max_impact"],0)
    def test_missing_meter_and_unexpected_cost(self):
        r=evaluate(4,1010,laws=("meter_missing","unexpected_cost"),kind_only=True)
        for law in ("meter_missing","unexpected_cost"):
            self.assertEqual(r["laws"][law][ActionKind.INTERRUPTIBLE.value]["isolated_padded"]["impact_violations"],0)
