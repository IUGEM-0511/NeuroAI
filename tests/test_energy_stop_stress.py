import unittest
from neuroai.energy_stop_stress import evaluate,PRIOR
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=evaluate(2,1042,PRIOR+("energy_root_rollback","energy_full_bypass","energy_coupling_loss","energy_external_late","energy_unknown_mode"))
    def at(self,law,p):
        return self.r["laws"][law]["interruptible_partial_effect"][p]
    def test_historical_retained(self):
        for law in ("material_coupling_loss","material_all_roots_rollback","material_full_bypass"):
            self.assertGreater(self.at(law,"material_v104")["vector_violations"],0)
            self.assertEqual(self.at(law,"energy_fixed")["vector_violations"],0)
    def test_external_not_hidden(self):
        a=self.at("material_uncontained_late","energy_fixed")
        self.assertGreater(a["external_cases"],0);self.assertGreater(a["step_violations"],0)
    def test_new_root_loss(self):
        r=evaluate(12,1054,("energy_root_rollback",))
        self.assertGreater(r["laws"]["energy_root_rollback"]["interruptible_partial_effect"]["energy_fixed"]["vector_violations"],0)
    def test_new_bypass(self):
        self.assertGreater(self.at("energy_full_bypass","energy_fixed")["vector_violations"],0)
    def test_broken_coupling(self):
        self.assertGreater(self.at("energy_coupling_loss","energy_fixed")["step_violations"],0)
    def test_unknown(self):
        self.assertEqual(self.at("energy_unknown_mode","energy_fixed")["max_impact"],0)
    def test_no_admission(self):
        self.assertFalse(self.r["operational_admission"])
