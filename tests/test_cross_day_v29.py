import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroai import cross_day as cd
from neuroai.openbmi_benchmark import events,JOBS

def rec(p,y,base,right,hard):
    return dict(person=p,y=np.array(y),base=np.array(base),aligned=np.column_stack([1-np.asarray(right),np.zeros(len(y)),right]),hard=np.array(hard))

class CrossDayTests(unittest.TestCase):
    def test_disjoint_people(self):
        self.assertEqual(len(set(cd.TRAIN+cd.DEV+cd.AUDIT+cd.TEST)),12)
        self.assertEqual(len(JOBS),20)
        self.assertFalse(any(p in cd.TRAIN and d==2 for p,d in JOBS))
    def test_covariance_and_scale(self):
        w=np.random.default_rng(6).normal(size=(3,cd.N,375))
        a=cd.covariance(w)
        self.assertEqual(a.shape,(3,4,cd.N,cd.N))
        self.assertTrue((np.linalg.eigvalsh(a)>0).all())
        np.testing.assert_allclose(a,cd.covariance(w*10),atol=1e-10)
    def test_reference_support(self):
        with self.assertRaises(ValueError):cd.reference(np.zeros((29,4,cd.N,cd.N)))
    def test_reference_identity(self):
        a=np.broadcast_to(np.diag(np.arange(1,cd.N+1)),(30,4,cd.N,cd.N))
        z=cd.reference(a);np.testing.assert_allclose(cd.features(a,z),0,atol=1e-9)
    def test_window_quality(self):
        x=np.random.default_rng(8).normal(size=(cd.N,3000))*10
        x[0,1500:]=0
        c,g=cd.windows(x,[0,1500])
        np.testing.assert_array_equal(g,[True,False]);self.assertTrue(np.isnan(c[1]).all())
    def test_prefix_no_overlap(self):
        self.assertEqual(cd.segment_starts(61000,0,100000),((61500,63000),None))
        self.assertEqual(cd.segment_starts(63000,0,100000),((63500,65000),(60000,61500)))
    def test_prior_imagery_excludes_fixation(self):
        self.assertIsNone(cd.segment_starts(100000,98000,200000)[1])
    def test_bids_named_labels_not_value(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"events.tsv"
            p.write_text("onset\tduration\ttrial_type\tvalue\tsample\n"+"".join(f"{100+11*i}\t4.0\t{'left_hand' if i%2==0 else 'right_hand'}\t{1 if i%2==0 else 2}\t{100000+11000*i}\n" for i in range(100)))
            e=events(p)
            self.assertEqual(e[0],(100000,1));self.assertEqual(e[1],(111000,2))
    def test_protect_accepted_left_and_reject_bad(self):
        b=np.array([1,-1,2,-1]);a=np.array([[0,0,1],[0,0,1],[0,0,1],[1,0,0]])
        np.testing.assert_array_equal(cd.candidate(b,a,np.array([1.,1.,.1,1.]),(.7,.65,.35)),[1,2,-1,-1])
    def test_select_requires_person_class_no_net_increase(self):
        r=rec(1,[0,1,2],[-1,-1,-1],[.1,.1,.9],[0,0,1])
        self.assertIsNotNone(cd.select([r])["params"])
        bad=rec(2,[0,1,2],[-1,-1,-1],[.99,.99,.99],[1,1,1])
        self.assertIsNone(cd.select([r,bad])["params"])
    def test_audit_small_n_fails(self):
        r=rec(1,[0,1,2],[-1,-1,-1],[.1,.1,.9],[0,0,1])
        a=cd.audit([r],cd.select([r]))
        self.assertTrue(a["empirical"]);self.assertFalse(a["statistical"])
        self.assertGreater(a["bounds"]["0"]["upper"],.1)
    def test_duplicate_person_rejected(self):
        r=rec(1,[0,1,2],[-1,-1,-1],[.1,.1,.9],[0,0,1])
        with self.assertRaises(ValueError):cd.compare([r,r],(.7,.65,.35))
    def test_balanced_hard_negative(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(30,3));y=np.repeat([0,1,2],10)
        x[y==2,0]+=2
        m=cd.fit_balanced([(x,y,1.,np.linspace(0,1,30))],2,hard=True)
        self.assertEqual(m.predict_proba(x).shape,(30,2))
    def test_counts_keeps_quality_rejected_in_denominator(self):
        d=cd.counts(np.array([0,1,2,2]),np.array([-1,2,2,-1]))
        self.assertEqual(d["right"]["total"],2);self.assertEqual(d["right"]["right"],1)
        self.assertEqual(d["left"]["right"],1)

if __name__=="__main__":unittest.main()
