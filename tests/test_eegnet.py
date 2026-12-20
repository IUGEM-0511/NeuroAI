import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Install optional PyTorch for EEGNet tests.") from exc
from neuroai.eegnet import EEGNet,mirror_eeg
from neuroai.eegnet_data import preprocess_epoch,TRAIN,VALIDATION,TEST
from neuroai.eegnet_benchmark import CONFIGS,model_from,export_parameters,restore_parameters,ensemble_proba

class TestEEGNet(unittest.TestCase):
    def test_group_split(self):
        self.assertEqual(len(set(TRAIN+VALIDATION+TEST)),109)
        self.assertFalse(set(TRAIN)&set(TEST))
        self.assertFalse(set(VALIDATION)&set(TEST))
    def test_preprocess(self):
        a=np.random.default_rng(5).normal(size=(21,480))
        x=preprocess_epoch(a,160)
        self.assertEqual(x.shape,(21,240))
        self.assertTrue(np.isfinite(x).all())
        with self.assertRaises(ValueError):preprocess_epoch(np.zeros((21,480)),160)
    def test_shape_gradient_and_mirror(self):
        torch.set_num_threads(1);m=EEGNet();x=torch.randn(4,21,240);y=torch.tensor([0,1,1,0])
        logits=m(x);self.assertEqual(logits.shape,(4,2));logits.sum().backward()
        a,b=mirror_eeg(x,y);aa,bb=mirror_eeg(a,b)
        torch.testing.assert_close(aa,x);torch.testing.assert_close(bb,y)
    def test_portable_parameters(self):
        torch.set_num_threads(1);m=model_from(CONFIGS[0]);x=np.random.default_rng(42).normal(size=(5,21,240)).astype("float32")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"params.json";export_parameters([m],[CONFIGS[0]],path)
            r=restore_parameters(path)
            np.testing.assert_allclose(ensemble_proba([m],x),ensemble_proba(r,x),atol=1e-7)

if __name__=="__main__":unittest.main()
