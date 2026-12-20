import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from neuroai.ensemble import (BANDS, MIRROR, build, choose_weights, export_bundle,
                              filterbank, load_bundle, predict_bundle, probabilities)
from neuroai.external_benchmark import COMMON, COMMON_MIRROR, target_epoch


class EnsembleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.x=np.random.default_rng(42).normal(size=(6,21,240)).astype(np.float32)

    def test_filterbank_shape_and_finite(self):
        fb=filterbank(self.x)
        self.assertEqual(fb.shape,(6,len(BANDS),21,240))
        self.assertTrue(np.isfinite(fb).all())

    def test_mirror_is_involution(self):
        self.assertEqual(tuple(MIRROR[i] for i in MIRROR),tuple(range(21)))
        self.assertEqual(len(COMMON),17)
        self.assertEqual(tuple(COMMON_MIRROR[i] for i in COMMON_MIRROR),tuple(range(17)))

    def test_architectures(self):
        a=build({"kind":"fbc","spatial":4,"dropout":.3})
        b=build({"kind":"shallow","filters":4,"kernel":25,"dropout":.3})
        for m,x in [(a,filterbank(self.x)),(b,self.x)]:
            p=probabilities(m,x)
            self.assertEqual(p.shape,(6,2))
            np.testing.assert_allclose(p.sum(1),1,atol=1e-6)

    def test_validation_selection(self):
        y=np.array([0,1,0,1]);g=np.array([1,1,2,2])
        good=np.eye(2)[y]*.8+.1;bad=good[:,::-1]
        w=choose_weights([good,bad],y,g)
        np.testing.assert_array_equal(w,[1,0])

    def test_bundle_roundtrip_and_bad_shape(self):
        configs=[{"kind":"fbc","spatial":4,"dropout":.3},
                 {"kind":"shallow","filters":4,"kernel":25,"dropout":.3}]
        models=[build(c) for c in configs]
        bundle=(models,configs,[.25,.75])
        before=predict_bundle(bundle,self.x)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"model.json";export_bundle(*bundle,f)
            after=predict_bundle(load_bundle(f),self.x)
            np.testing.assert_allclose(before,after,atol=1e-6)
            with self.assertRaises(ValueError):predict_bundle(load_bundle(f),self.x[:,:20])

    def test_external_epoch(self):
        raw=np.random.default_rng(1).normal(size=(17,750))
        v=target_epoch(raw,250)
        self.assertEqual(v.shape,(17,240))
        self.assertTrue(np.isfinite(v).all())
        with self.assertRaises(ValueError):target_epoch(np.zeros((17,750)),250)


if __name__=="__main__":unittest.main()
