import unittest
from neuroai.persistent_execution_stress import evaluate

class StressTests(unittest.TestCase):
    def test_early_no_normal_cases(self):
        # Early withdrawal grid has no no-release cases. The overall normal
        # completion is undefined, not zero and not a TypeError.
        r=evaluate(1,993,("software_rollback_restart",),early=True)
        for v in next(iter(r["totals"].values())).values():self.assertIsNone(v["normal_fraction"])
    def test_common_root_counterexample(self):
        r=evaluate(1,993,("software_rollback_restart","all_roots_rollback_restart"),early=True)
        k="interruptible_partial_effect"
        a=r["laws"]["software_rollback_restart"][k]["durable_padded32"]
        b=r["laws"]["all_roots_rollback_restart"][k]["durable_padded32"]
        self.assertLessEqual(a["max_total"],32)
        self.assertGreater(b["max_total"],32)
if __name__=="__main__":unittest.main()
