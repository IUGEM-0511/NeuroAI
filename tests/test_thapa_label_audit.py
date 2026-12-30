import hashlib,json,tempfile,unittest
from pathlib import Path
from neuroai.thapa_label_audit import audit
class MetadataTests(unittest.TestCase):
    def test_trace(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);entries=[]
            for name,raw in (
                ("sub-1/ses-0/eeg/sub-1_ses-0_task-imagery_run-0_events.tsv",b"onset\ttrial_type\n1.0\tTgt1\n"),
                ("sourcedata/sub-01/ses-01/eeg/sub-01_ses-01_task-reachingandgrasping_run-0001_events.tsv",b"onset\ttrial_type\n0\ttrial_start\n1\tTgt1\n2\ttrial_end\n"),
                ("sub-1/ses-0/eeg/sub-1_ses-0_task-imagery_run-0_channels.tsv",b"name\ttype\tdescription\nC3\tEEG\tEEG\n")):
                sha=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
                (p/sha).write_bytes(raw);entries.append({"sha":sha,"paths":[name]})
            (p/"index.json").write_text(json.dumps(entries))
            r=audit(p);self.assertEqual(r["matching_target_and_onset_runs"],1);self.assertEqual(r["target_count"],1)
            self.assertEqual(r["source_trial_structure"],{"closed_trials":1,"one_target":1});self.assertEqual(r["explicit_cancellation_labels"],{});self.assertFalse(r["autonomous_cancellation_verified"])
            (p/entries[0]["sha"]).write_text("invalid")
            with self.assertRaises(ValueError):audit(p)
