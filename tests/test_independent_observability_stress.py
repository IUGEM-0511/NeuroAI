import unittest
from neuroai.independent_observability_stress import evaluate,PRIOR
class FaultTests(unittest.TestCase):
    def test_prior(self):
        r=evaluate(2,1022,PRIOR)
        self.assertEqual(len(r["prior_failures"]),6)
        for law in PRIOR:self.assertEqual(r["laws"][law]["interruptible_partial_effect"]["terminal_fixed"]["vector_violations"],0)
        self.assertFalse(r["operational_admission"])
    def test_joint_failures(self):
        r=evaluate(2,1032,("origin_a_under","origins_common_under","roots_rollback_witnesses_retained",
                           "roots_and_witnesses_rollback","terminal_full_bypass","late_multi_axis_excursion"))
        k="interruptible_partial_effect";p="terminal_fixed"
        self.assertEqual(r["laws"]["origin_a_under"][k][p]["step_violations"],0)
        self.assertGreater(r["laws"]["origins_common_under"][k][p]["vector_violations"],0)
        self.assertEqual(r["laws"]["roots_rollback_witnesses_retained"][k][p]["vector_violations"],0)
        self.assertGreater(r["laws"]["roots_and_witnesses_rollback"][k][p]["vector_violations"],0)
        self.assertGreater(r["laws"]["terminal_full_bypass"][k][p]["vector_violations"],0)
        self.assertGreater(r["laws"]["late_multi_axis_excursion"][k][p]["step_violations"],0)
