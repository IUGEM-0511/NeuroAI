import json,hashlib,unittest
from neuroai.exoskeleton_label_audit import audit
def blob(path,s):
    b=s.encode();return dict(path=path,sha=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),content=s)
P="sub-01/ses-02/eeg/sub-01_ses-02_task-trial01_acq-infoclosedloop_events."
class AuditTests(unittest.TestCase):
    def data(self):
        return [blob(P+"tsv","onset\tduration\ttrial_type\n0\t1\tx1\n"),blob(P+"json",json.dumps({"trial_type":{"Description":"prediction","Levels":{"x1":"1: Stop"}}}))]
    def test_prediction_not_ground_truth(self):
        a=audit(self.data());self.assertFalse(a["admission"]);self.assertEqual(a["event_rows"],1)
    def test_hash_mismatch(self):
        a=self.data();a[0]["content"]+="\n"
        with self.assertRaises(ValueError):audit(a)
    def test_unknown_label(self):
        a=self.data();a[0]=blob(P+"tsv","onset\tduration\ttrial_type\n0\t1\tx2\n")
        with self.assertRaises(ValueError):audit(a)
    def test_duplicate(self):
        a=self.data()
        with self.assertRaises(ValueError):audit(a+a)
