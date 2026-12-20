import unittest
import tempfile
from pathlib import Path
import numpy as np
from neuroai.data import synthetic
from neuroai.model import bandpower, evaluate
from neuroai.report import render

class TestBaseline(unittest.TestCase):
    def test_features(self):
        d = synthetic()
        f = bandpower(d.x, d.fs)
        self.assertEqual(f.shape, (96, 6))
        self.assertTrue(np.isfinite(f).all())
    def test_grouped_predictions(self):
        d = synthetic(); m = evaluate(d)
        self.assertEqual(m['n_groups'], 4)
        self.assertEqual(sum(sum(r) for r in m['confusion_matrix']), len(d.y))
        self.assertEqual(sum(f['trials'] for f in m['folds']), len(d.y))
        self.assertGreater(m['balanced_accuracy'], .8)  # synthetic sanity check only
    def test_invalid_input(self):
        with self.assertRaises(ValueError): bandpower(np.zeros((2, 1, 4)), 160)
    def test_report(self):
        d = synthetic(); m = evaluate(d)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.html'; render(d, m, path)
            html = path.read_text()
            self.assertIn('SYNTHETIC DEMO', html)
            self.assertIn('Confusion matrix', html)
            self.assertEqual(html.count('data:image/png;base64,'), 2)

if __name__ == '__main__': unittest.main()
