import unittest
from neuroai.system_boundary_audit import (FAULTS,POLICIES,combined_case,composition_audit,
    dependency_audit,mechanical_audit,minimal_cuts)
from neuroai.energy_dynamics import Design,scenario
from neuroai.system_boundary_replay import replay

class BoundaryContracts(unittest.TestCase):
    def test_minimal_hitting_sets(self):
        self.assertEqual(minimal_cuts([{"host","a"},{"host","b"}]),[["host"],["a","b"]])
        with self.assertRaises(ValueError):minimal_cuts([set()])
    def test_no_independence_claim_and_no_post_as_pre(self):
        r=dependency_audit()
        self.assertFalse(r["real_independence_verified"])
        self.assertTrue(all("host" in x["single_domain_cuts"] for x in r["hazards"].values()))
        self.assertTrue(all(r["paths"][p]["phase"]!="post" for h in r["hazards"].values() for p in h["paths"]))
        self.assertTrue(all(h["verified_independent_paths"]==0 for h in r["hazards"].values()))
    def test_no_fault_parity(self):
        d=Design(32,24,3,1)
        for p in POLICIES:
            for release in (None,0,1,5):
                a=combined_case(d,p,10,release);b=scenario(d,p,10,release)
                for k in ("travel","work","commands","completed","post_release_travel"):self.assertEqual(a[k],b[k])
    def test_no_actual_stop_guarantee_under_combination(self):
        d=Design(32,24,3,0)
        a=combined_case(d,"fixed_stop",10,1,FAULTS,48)
        b=combined_case(d,"fixed_stop",10,1,FAULTS,96)
        self.assertTrue(a["exceeded_travel"])
        self.assertTrue(a["unconfirmed_rest"])
        self.assertGreater(b["travel"],a["travel"])
        self.assertGreater(b["final_speed"],0)
    def test_unseen_release_is_scored_against_truth(self):
        d=Design(64,36,3,0)
        a=combined_case(d,"fixed_stop",10,0,("release_unseen",))
        self.assertTrue(a["release_unseen"])
        self.assertGreater(a["post_release_travel"],0)
    def test_late_external_motion_after_rest_stays_visible(self):
        d=Design(64,36,3,0)
        a=combined_case(d,"fixed_stop",2,0,("external_after_rest",))
        self.assertTrue(a["reactivated_after_rest"])
        self.assertEqual(a["external_translation"],9)
        self.assertGreater(a["post_release_travel"],0)
    def test_conflicting_outer_gate_without_hardware_claim(self):
        a=composition_audit()
        self.assertEqual(a["old_unmodified_drive_pulses"],16)
        self.assertEqual(a["nested_drive_pulses"],14)
        self.assertEqual(a["inner_stop_remaining_before"],2)
        self.assertFalse(a["brake_through_closed_outer"])
        self.assertTrue(a["brake_direct_from_reserved_escrow"])
        self.assertTrue(a["scalar_default_redundant_if_vector_bound_truthful"])
        self.assertEqual(a["outer_charged"],a["outer_stage_charged"])
    def test_malformed_inputs_and_archive(self):
        with self.assertRaises(ValueError):combined_case(Design(32,24,3,0),"fixed_stop",2,0,("typo",))
        with self.assertRaises(ValueError):combined_case(Design(32,24,3,0),"fixed_stop",2,0,horizon=0)
        with self.assertRaises(ValueError):replay({"version":"unknown"})
    def test_factorial_and_baseline_parity(self):
        r=mechanical_audit()
        self.assertEqual(r["combinations"],128)
        self.assertEqual(r["paired_cases"],24576)
        self.assertEqual(r["single_fault_profile_parity"],4032)
        self.assertEqual(r["results"]["nominal"]["fixed_stop"]["any_bound_or_stop_failure"],0)
        self.assertEqual(r["results"]["+".join(FAULTS)]["fixed_stop"]["any_bound_or_stop_failure"],192)
        self.assertFalse(r["operational_admission"])
