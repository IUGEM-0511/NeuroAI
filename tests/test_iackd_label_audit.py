import hashlib,json,tempfile,unittest
from pathlib import Path
from neuroai.iackd_label_audit import audit
class MetadataAuditTests(unittest.TestCase):
    def test_event_and_channel_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);entries=[]
            for name,raw in (("events",b"trial_type\tcongruency\nexecution\tcongruent\nhit\tcongruent\n"),
                             ("channels",b"name\ttype\tdescription\nC3\tEEG\tEEG\n")):
                sha=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
                (p/sha).write_bytes(raw);entries.append({"sha":sha,"paths":[f"sub-1/eeg/sub-1_task-test_{name}.tsv"]})
            (p/"index.json").write_text(json.dumps(entries))
            r=audit(p);self.assertEqual(r["matched_run_stems"],1);self.assertEqual(r["event_types"],{"execution":1,"hit":1})
            self.assertFalse(r["autonomous_cancellation_verified"]);self.assertFalse(r["raw_eeg_loaded"])
            (p/entries[0]["sha"]).write_text("invalid")
            with self.assertRaises(ValueError):audit(p)
