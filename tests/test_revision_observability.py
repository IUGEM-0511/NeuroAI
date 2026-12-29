import unittest
import numpy as np
from neuroai.revision_observability import FIT,REUSED,NEW,evaluate

class RevisionObservabilityTests(unittest.TestCase):
    def test_frozen_fit_and_independent_held(self):
        rng=np.random.default_rng(52)
        data={}
        for p in FIT+REUSED+NEW:
            y=np.tile([0,1],4);g=np.repeat(np.arange(4),2)
            x=rng.normal(size=(8,25));x[:,10:15]+=y[:,None]
            data[p]=(x,rng.normal(size=(8,6)),y,g)
        r=evaluate(data,{})
        # Changing one held cohort must not change any predictions in the other.
        p=NEW[0]
        x,c,y,g=data[p]
        data[p]=(x+100,c,1-y,g)
        s=evaluate(data,{})
        for family in r["models"]:
            self.assertEqual(r["models"][family][str(NEW[1])],s["models"][family][str(NEW[1])])
        self.assertFalse(r["operational_admission"])
        self.assertEqual(r["combined_fit_pair_permutation"]["n"],200)

if __name__=="__main__":unittest.main()
