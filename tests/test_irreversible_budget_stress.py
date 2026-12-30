import unittest
from neuroai.irreversible_budget_stress import evaluate
class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=evaluate(1,1003,("all_roots_rollback_restart","all_physical_gates_bypass",
            "joint_all_roots_rollback","joint_all_gates_bypass","denial_then_rollback","joint_software_history_rollback"),early=True)
    def row(self,law,profile="fused_padded32"):return self.out["laws"][law]["interruptible_partial_effect"][profile]
    def test_software_root_rollback(self):
        self.assertLessEqual(self.row("all_roots_rollback_restart")["max_total"],32)
        self.assertLessEqual(self.row("joint_software_history_rollback")["max_total"],32)
    def test_previous_bypass(self):self.assertEqual(self.row("all_physical_gates_bypass")["max_total"],32)
    def test_all_root_counterexample(self):self.assertGreater(self.row("joint_all_roots_rollback")["max_total"],32)
    def test_all_gates_counterexample(self):self.assertGreater(self.row("joint_all_gates_bypass")["max_total"],32)
    def test_denial_no_reset(self):self.assertEqual(self.row("denial_then_rollback")["max_total"],0)
if __name__=="__main__":unittest.main()
