import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from neuroai.phase1_closeout import audit, load_index, summary, validate_index


class Phase1CloseoutTests(unittest.TestCase):
    def test_packaged_index(self):
        r = summary()
        self.assertEqual(r["indexed_versions"], 107)
        self.assertEqual(sum(r["evidence_dispositions"].values()), 107)
        self.assertEqual(r["evidence_dispositions"]["code_and_tests_only"], 5)
        self.assertFalse(r["operational_admission"])
        self.assertFalse(r["hardware_validated"])

    def test_missing_version(self):
        idx = load_index()
        idx["versions"].pop(41)
        with self.assertRaises(ValueError):
            validate_index(idx)

    def test_duplicate_commit(self):
        idx = load_index()
        idx["versions"][1]["sha"] = idx["versions"][0]["sha"]
        with self.assertRaises(ValueError):
            validate_index(idx)

    def test_invalid_path(self):
        idx = load_index()
        idx["versions"][0]["sources"][0]["path"] = "../private"
        with self.assertRaises(ValueError):
            validate_index(idx)

    def test_no_authority(self):
        idx = load_index()
        for field in ("operational_admission", "hardware_validated"):
            mutated = copy.deepcopy(idx)
            mutated[field] = True
            with self.assertRaises(ValueError):
                validate_index(mutated)

    def test_replay_matches_or_fails(self):
        with tempfile.TemporaryDirectory() as td, patch(
                "neuroai.integration_audit.audit", return_value={"paired_cases": 1008, "operational_admission": False}
        ), patch("neuroai.integration_audit.verify_history", return_value={"matched": True}):
            path = Path(td) / "reference.json"
            path.write_text(json.dumps({"paired_cases": 1008, "operational_admission": False,
                                        "historical_verification": {"matched": True}}))
            with self.assertRaises(AssertionError):
                audit(previous_integration=path)
            r = audit(historical_dir=td, previous_integration=path)
            self.assertTrue(r["previous_integration_verification"]["matched"])
            self.assertFalse(r["operational_admission"])
            path.write_text("{}")
            with self.assertRaises(AssertionError):
                audit(historical_dir=td, previous_integration=path)

    def test_no_reference_not_claimed(self):
        with patch("neuroai.integration_audit.audit", return_value={"paired_cases": 1008}):
            self.assertFalse(audit()["previous_integration_verification"]["compared"])
