import unittest
import numpy as np
from neuroai.stop_deconfounding import bracket,weights,motion_features

class DeconfoundingTests(unittest.TestCase):
    def test_unique_time_brackets(self):
        s=[(1,10,None),(2,20,None),(3,50,None)]
        w=[(10,5,None),(11,15,None),(12,40,None),(13,60,None)]
        self.assertEqual(bracket(s,w),[(1,10,11),(3,12,13)])
        self.assertEqual(bracket(s,w,max_gap=2),[])
    def test_linear_time_null(self):
        a=np.array([[10.,4.,12.],[30.,20.,45.]])
        w=weights(a);np.testing.assert_allclose(a[:,0],(a[:,1:]*w[:,1:]).sum(axis=1))
        with self.assertRaises(ValueError):weights(np.array([[1.,2.,3.]]))
    def test_no_post_marker_samples_and_gap_rejection(self):
        t=np.arange(0.,10.,1/128);g=np.ones((len(t),3));a=np.ones_like(g)
        s=[(t,g,a,128)]*3;b=motion_features(s,5.)
        g[t>=4.75]=1e6;a[t>=4.75]=1e6
        np.testing.assert_allclose(b,motion_features(s,5.))
        mask=~((t>4)&(t<4.2));self.assertIsNone(motion_features([(t[mask],g[mask],a[mask],128)]*3,5.))
if __name__=="__main__":unittest.main()
