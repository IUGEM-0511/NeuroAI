import unittest
import numpy as np
from neuroai.signal_guard import SignalShiftGuard,shift_features

class SignalGuardTests(unittest.TestCase):
    def test_spectral_shift_guard(self):
        rng=np.random.default_rng(14)
        t=np.arange(375)/250.
        x=(10*np.sin(2*np.pi*10*t)[None,None,:]+rng.normal(0,.2,(60,17,375))).astype(np.float32)
        guard=SignalShiftGuard.fit(x)
        good=guard.accept(x)
        noisy=guard.accept(x+rng.normal(0,10,x.shape))
        self.assertGreater(good.mean(),.9)
        self.assertLess(noisy.mean(),.1)
        self.assertEqual(shift_features(x[:3]).shape,(3,4))

    def test_guard_invalid_signal(self):
        with self.assertRaises(ValueError):SignalShiftGuard.fit(np.ones((30,17,375)))
        with self.assertRaises(ValueError):SignalShiftGuard.fit(np.random.default_rng(1).normal(size=(29,17,375)))
        g=SignalShiftGuard(np.ones(4))
        with self.assertRaises(ValueError):g.accept_features(np.array([[0,0,0,np.nan]]))

if __name__=="__main__":unittest.main()
