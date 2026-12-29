import unittest
import numpy as np
from neuroai.withhold_transfer import speed_pairs, SpeedResidual

class TransferTests(unittest.TestCase):
    def test_fast_slow_only_and_same_block(self):
        a=np.array([[1,0,1,.30,0],[1,0,1,.50,1],
                    [2,0,1,.5,2],[1,1,0,0,3],[1,0,1,.40,4]])
        p=speed_pairs(a)
        self.assertEqual(p.tolist(),[[1,0]])
    def test_no_pair_outside_caliper(self):
        a=np.array([[1,0,1,.30,0],[1,0,1,.5,21]])
        self.assertEqual(speed_pairs(a).shape,(0,2))
    def test_projection_removes_only_fitted_normal(self):
        rng=np.random.default_rng(4)
        y=np.tile([0,1],30);p=np.repeat(np.arange(6),10)
        x=rng.normal(size=(60,5));x[:,0]+=y*3
        h=SpeedResidual().fit(x,y,p)
        self.assertTrue(np.allclose(h.transform(x)@h.w,0,atol=1e-9))
        a=rng.normal(size=(10,5))
        self.assertTrue(np.allclose(h.transform(a)@h.w,0,atol=1e-9))
    def test_checksum_validation(self):
        from pathlib import Path
        import tempfile,json,hashlib
        from neuroai.withhold_transfer import verify_checkpoint
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"x.npz").write_bytes(b"test")
            (p/"checkpoint_sha256.json").write_text(json.dumps({"x.npz":hashlib.sha256(b"test").hexdigest()}))
            self.assertEqual(verify_checkpoint(p),1)
            (p/"x.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_checkpoint(p)
