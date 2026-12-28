"""Unit tests are constructed fixtures, never empirical EEG validation."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroai import evidence_reliability as er,evidence_reliability_data as ed

def fixture(n=40):
    rng=np.random.default_rng(78)
    y=np.tile([0,1],n//2);p=np.repeat(np.arange(1,5),n//4)
    return dict(y=y,domain=np.full(n,"fixture"),person=p,task=np.where(y,"MI","cognition"),
       power=rng.normal(size=(n,7,5)),record=np.array([f"record-{i}" for i in p]),trial=np.arange(n))

class ReliabilityTests(unittest.TestCase):
    def test_candidate_excludes_previous_motor(self):
        self.assertEqual(er.candidates([-1,0,1,2,0,-1],[1,1,1,1,0,-1]).tolist(),[True,True,False,False,False,False])
    def test_candidate_rejects_invalid_label(self):
        with self.assertRaises(ValueError):er.candidates([3],[1])
    def test_candidate_rejects_bad_length(self):
        with self.assertRaises(ValueError):er.candidates([0,1],[1])
    def test_missing_veto_blocks(self):
        np.testing.assert_array_equal(er.select_additions([1,1],[.99,.99],[np.nan,.1],.7,.5),[0,1])
    def test_missing_rank_blocks(self):
        np.testing.assert_array_equal(er.select_additions([1,1],[np.nan,.99],[.1,.1],.7,.5),[0,1])
    def test_unselected_cutoff_blocks(self):
        self.assertFalse(er.select_additions([1],[.99],[.01],None,.5).any())
    def test_veto_only_candidates(self):
        np.testing.assert_array_equal(er.select_additions([0,1,1],[.99,.99,.99],[0,.6,.5],.7,.5),[0,0,1])
    def test_invalid_cutoff(self):
        with self.assertRaises(ValueError):er.select_additions([1],[.5],[.5],1.2,.5)
    def test_transition_additive(self):
        v=er.transition(np.array([1,0,1,0]),[1,1,0,0],[1,1,0,0],[0,0,1,1])
        self.assertEqual((v["recovered_positive"],v["newly_motor_negative"],v["legacy_negative"],v["proposed_negative"]),(1,1,1,2))
    def test_transition_no_netting(self):
        with self.assertRaises(ValueError):er.transition([1,0],[1,0],[0,1])
    def test_transition_no_legacy_overlap(self):
        with self.assertRaises(ValueError):er.transition([1],[1],[1],[1])
    def test_cutoff_blocks_if_all_false_tied(self):
        r=fixture()
        v,rows=er.choose_cutoffs(r,np.ones(40,bool),np.full(40,.85),np.zeros(40),frozenset())
        self.assertIsNone(v);self.assertEqual(len(rows),len(er.RANK_CUTS)*len(er.VETO_CUTS))
    def test_cutoff_accepts_only_distinct_true(self):
        r=fixture();rank=np.where(r["y"],.8,.2)
        v,_=er.choose_cutoffs(r,np.ones(40,bool),rank,np.full(40,.1),frozenset())
        self.assertEqual(v["newly_motor_negative"],0);self.assertEqual(v["recovered_positive"],20)
    def test_counter_can_enable_rank_recovery(self):
        r=fixture();rank=np.full(40,.8);counter=np.where(r["y"],.1,.9)
        v,_=er.choose_cutoffs(r,np.ones(40,bool),rank,counter,frozenset())
        n,_=er.choose_cutoffs(r,np.ones(40,bool),rank,np.zeros(40),frozenset(),True)
        self.assertIsNotNone(v);self.assertIsNone(n)
    def test_calibration_disjoint(self):
        r=fixture()
        with self.assertRaises(ValueError):er.choose_cutoffs(r,np.ones(40),np.ones(40),np.zeros(40),{"fixture:1"})
    def test_counter_no_central_imputation(self):
        r=fixture();x=er.counter_features(r);r["power"][0,0,0]=np.nan
        t=er.counter_features(r)
        self.assertTrue(np.isnan(t[0]).all());np.testing.assert_allclose(t[1:],x[1:])
    def test_counter_no_metadata(self):
        r=fixture();a=er.counter_features(r);r["task"][:]="other";r["person"]+=100;r["y"]=1-r["y"]
        np.testing.assert_array_equal(er.counter_features(r),a)
    def test_counter_does_not_use_central_values(self):
        r=fixture();a=er.counter_features(r);r["power"][:,:3]+=99
        np.testing.assert_array_equal(er.counter_features(r),a)
    def test_witness_rejects_insufficient_candidate_fit(self):
        r=fixture()
        with self.assertRaises(ValueError):er.Witness("rank").fit(r,np.ones((40,2)),r["y"]==1)
    def test_witness_missing_scores(self):
        r=fixture();x=er.counter_features(r);h=er.Witness("counter").fit(r,x,np.ones(40,bool));x[0]=np.nan
        p=h.score(x);self.assertTrue(np.isnan(p[0]));self.assertTrue(np.isfinite(p[1:]).all())
    def test_weights_equal_class_and_people(self):
        r=fixture();w=er.weights(r,r["y"],np.ones(40,bool))
        self.assertAlmostEqual(w[r["y"]==0].sum(),w[r["y"]==1].sum())
        self.assertAlmostEqual(w[r["person"]==1].sum(),w[r["person"]==2].sum())
    def test_paired_candidate_auc_common(self):
        r=fixture();a=r["y"].astype(float);b=a.copy();b[0]=np.nan
        v=er.candidate_auc(r,np.ones(40,bool),{"a":a,"b":b});self.assertEqual(v["paired"],39);self.assertEqual(v["metrics"]["a"]["auc"],1.)
    def test_trial_audit_no_window_double_count(self):
        r=dict(y=np.array([0,0,1,1]),record=np.array(["a"]*4),trial=np.array([1,1,2,2]))
        v=er.trial_audit(r,[1,1,1,1],[1,1,0,1]);self.assertEqual(v["0"],dict(total=1,candidate=1,accepted=1));self.assertEqual(v["1"]["accepted"],1)
    def test_cmx_clock_and_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.tsv";p.write_text("onset\tduration\ttrial_type\n1\t0.5\ttarget\n3\t0.5\ttarget\n3.8\t0.5\ttarget\n")
            a,b,tr,n=ed.targets(p,1250,250.)
            self.assertEqual(n,3);self.assertEqual(tr.tolist(),[0]);self.assertEqual(a.tolist(),[375])
    def test_cmx_reject_bad_annotation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.tsv";p.write_text("onset\tduration\ttrial_type\n-1\t0.5\ttarget\n")
            with self.assertRaises(ValueError):ed.targets(p,1000,250.)
    def test_rank_features_requires_calibration(self):
        class Fake:
            cut=None
            def raw(self,r):return np.zeros((len(r["y"]),2)),np.ones((len(r["y"]),2))
        r=fixture()
        with self.assertRaises(ValueError):er.rank_features(r,Fake(),Fake(),np.ones(40),np.ones(40))

if __name__=="__main__":unittest.main()
