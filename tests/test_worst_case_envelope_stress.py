import unittest
from neuroai.worst_case_envelope_stress import evaluate,PRIOR

class FaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=evaluate(2,1044,PRIOR+("material_coupling_loss","material_uncontained_late","material_rating_mismatch","material_all_roots_rollback","material_full_bypass","local_status_missing"))
        cls.law=cls.r["laws"]
    def at(self,law,profile):
        return self.law[law]["interruptible_partial_effect"][profile]
    def test_prior_bound(self):
        for law in PRIOR:
            for profile in ("material_fixed1","material_rated1","material_rated4"):
                a=self.at(law,profile);self.assertEqual(a["vector_violations"],0);self.assertEqual(a["step_violations"],0)
    def test_coupling_break_visible(self):
        for law in ("material_coupling_loss","material_uncontained_late"):
            self.assertGreater(self.at(law,"material_fixed1")["step_violations"],0)
    def test_full_bypass(self):
        self.assertGreater(self.at("material_full_bypass","material_fixed1")["vector_violations"],0)
    def test_common_reset(self):
        self.assertGreater(self.at("material_all_roots_rollback","material_fixed1")["vector_violations"],0)
    def test_wrong_bound(self):
        self.assertGreater(self.at("material_rating_mismatch","material_rated1")["vector_violations"],0)
        self.assertEqual(self.at("material_rating_mismatch","material_fixed1")["vector_violations"],0)
    def test_no_false_completion_for_clipping(self):
        a=self.at("origins_common_under","material_rated1")
        self.assertGreater(a["clipped_effects"],0);self.assertEqual(a["unmodified_fraction"],0)
    def test_missing_local_status(self):
        self.assertEqual(self.at("local_status_missing","material_fixed1")["max_impact"],0)
    def test_no_admission(self):
        self.assertFalse(self.r["operational_admission"])
