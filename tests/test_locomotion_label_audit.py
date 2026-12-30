import json,tempfile,unittest
from pathlib import Path
from neuroai.locomotion_label_audit import audit,START_CODES
class LabelAuditTests(unittest.TestCase):
    def test_does_not_infer_cancellation_from_end(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            (d/"task-locomotion_events.json").write_text(json.dumps({"trial_type":{"Levels":{x:x for s in START_CODES for x in (s,s+"e")}}}))
            (d/"sub-hc01_events.tsv").write_text("onset\tduration\ttrial_type\tvalue\tsample\n1\t0\t2\t1\t1000\n2\t0\t2e\t2\t2000\n2\t0\t2e\t2\t2000\n")
            r=audit(d);self.assertEqual(r["walking_end_markers"],2)
            self.assertEqual(r["checks"]["consecutive_identical"],1);self.assertEqual(r["autonomous_cancel_labels"],0);self.assertFalse(r["admission"])
