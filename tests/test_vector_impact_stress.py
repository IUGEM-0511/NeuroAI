import unittest
from neuroai.vector_impact_stress import evaluate,simulate,parent_law,PROFILES
from neuroai.execution_isolation import ActionKind
from neuroai.execution_isolation_stress import parents
from neuroai.staged_execution_stress import EXTRA

class StressTests(unittest.TestCase):
    def test_prior_and_remaining(self):
        r=evaluate(2,1012,("full_physical_rollback","full_physical_bypass","shared_travel_source_fault","vector_full_bypass"),False,True)
        for law in ("full_physical_rollback","full_physical_bypass"):
            rows=r["laws"][law]["interruptible_partial_effect"]
            self.assertEqual(rows["vector_fixed"]["vector_violations"],0)
        rows=r["laws"]["shared_travel_source_fault"]["interruptible_partial_effect"]
        self.assertGreater(rows["vector_fixed"]["step_violations"],0)
        rows=r["laws"]["vector_full_bypass"]["interruptible_partial_effect"]
        self.assertGreater(rows["vector_fixed"]["vector_violations"],0)
        self.assertFalse(r["operational_admission"])
    def test_irreversible_no_effects(self):
        law="vector_full_bypass"; b=parent_law(law)
        parent=parents(123,EXTRA.get(b,b),None)["covered_recovered"]
        for p in PROFILES:
            r=simulate(123,law,None,ActionKind.IRREVERSIBLE,p,parent)
            # Under complete modeled physical bypass irreversible protection
            # must not be assumed; compare the inherited explicit policy.
            self.assertEqual(r["vector_total"],[0,0,0,0])
