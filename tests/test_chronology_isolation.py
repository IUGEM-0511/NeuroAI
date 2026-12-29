import unittest
import numpy as np
from neuroai.chronology_isolation import nearest_pairs,greedy_pairs,paired_rank,FIT,FRESH
class ChronologyTests(unittest.TestCase):
    def test_independent_cohort(self):
        self.assertFalse(set(FIT)&set(FRESH));self.assertEqual(len(FRESH),14)
    def test_global_pair_selects_closest_not_first(self):
        a=np.array([[1,1,0,1,0],[1,1,0,1,100],[1,1,1,.3,101],[1,0,1,.3,101]])
        np.testing.assert_array_equal(nearest_pairs(a),[[1,2]])
        np.testing.assert_array_equal(greedy_pairs(a),[[0,2]])
    def test_caliper_block_and_no_reuse(self):
        a=np.array([[1,1,0,1,10],[1,1,0,1,12],[1,1,1,.3,11],[2,1,1,.3,10],[1,1,1,.3,90]])
        pairs=nearest_pairs(a)
        self.assertEqual(len(pairs),1);self.assertEqual(pairs[0,1],2)
    def test_max_cardinality_then_distance(self):
        a=np.array([[1,1,0,1,0],[1,1,0,1,5],[1,1,1,.3,4],[1,1,1,.3,9]])
        pairs=nearest_pairs(a,5)
        self.assertEqual(len(pairs),2);self.assertEqual(len(np.unique(pairs)),4)
    def test_pair_rank(self):
        y=np.array([1,0,1,0]);z=np.array([.8,.7,.1,.2]);p=np.array([1,1,2,2]);g=np.array(["a","a","b","b"])
        self.assertEqual(paired_rank(y,z,p,g)["macro"],.5)
