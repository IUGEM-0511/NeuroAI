import unittest
import numpy as np
from neuroai import autonomous_calibration as a
from neuroai import autonomous_benchmark as b
from neuroai import autonomous_data as d
from neuroai import autonomous_rest as rest
from neuroai import fewshot_personal as f
from neuroai import cross_day as cd

def fixture(n=80):
    y=np.resize([0,1,2,3,0,1,2,3],n)
    c=np.broadcast_to(np.eye(9),(n,2,4,9,9)).copy()
    c[y==1,...,4,4]*=3;c[y==2,...,6,6]*=3;c[y==3,...,5,5]*=3
    c[y==0,...,0,0]*=2
    return dict(domain="fake",p=1,day=1,y=y,c=c,trial=np.arange(n),ok=np.ones(n,bool),ref_ok=True,ref=np.broadcast_to(np.eye(9),(4,9,9)).copy())
class Source:
    def __init__(self):
        self.means={k:np.broadcast_to(np.eye(9)/9,(2,4,9,9)).copy() for k in a.STAGES}
        self.filters={k:f.filters(v) for k,v in self.means.items()}
    def score(self,z):return np.tile([.55,.5,.55],(len(z["trial"]),1))
class Tests(unittest.TestCase):
    def test_oracle_budget(self):
        o=a.Oracle(np.arange(5),np.arange(5),2)
        _,y=o.query([0]);self.assertEqual(y.tolist(),[0]);o.query([0,1])
        with self.assertRaises(ValueError):o.query([2])
    def test_oracle_trial_groups(self):
        o=a.Oracle(np.repeat(np.arange(3),2),np.arange(6),1)
        m,y=o.query([1]);self.assertEqual(m.sum(),2);self.assertEqual(y.tolist(),[2,3])
    def test_oracle_unknown(self):
        with self.assertRaises(ValueError):a.Oracle([0],[1],1).query([1])
    def test_loss_requires_distinct_trials(self):
        self.assertIsNone(a.loss_by_class(np.array([0,0,1,1],bool),np.full(4,.5),np.array([0,0,1,1])))
    def test_balanced_loss(self):
        l=a.loss_by_class(np.array([0,0,1,1],bool),np.array([.1,.1,.9,.9]),np.arange(4))
        np.testing.assert_allclose(l,-np.log(.9))
    def test_loss_trial_weighted(self):
        l=a.loss_by_class(np.array([0,0,0,1,1],bool),np.array([.1,.1,.3,.9,.9]),np.array([0,0,1,2,3]))
        self.assertAlmostEqual(l[0],(-np.log(.9)-np.log(.7))/2)
    def test_gate_needs_gain(self):
        self.assertFalse(a.acceptable(np.ones(2),np.ones(2)))
        self.assertTrue(a.acceptable(np.ones(2),np.array([.9,.9])))
    def test_gate_no_class_harm(self):
        self.assertFalse(a.acceptable(np.ones(2),np.array([.4,1.07])))
    def test_gate_missing(self):self.assertFalse(a.acceptable(None,np.ones(2)))
    def test_active_deterministic(self):
        t=np.arange(5);s=np.tile([.5,.5,.5],(5,1));x=np.ones((5,3))
        k=a.choose(t,t,np.ones(5,bool),s,x,"hand",[],"active",np.random.default_rng(1))
        self.assertEqual(k,0)
    def test_active_prefers_uncertain(self):
        t=np.arange(3);s=np.tile([.9,.5,.9],(3,1));s[:,1]=[.01,.5,.99]
        self.assertEqual(a.choose(t,t,np.ones(3,bool),s,np.ones((3,3)),"hand",[],"active",np.random.default_rng(1)),1)
    def test_low_quality_excluded(self):
        t=np.arange(3);s=np.full((3,3),.5)
        self.assertNotEqual(a.choose(t,t,np.array([False,True,True]),s,np.ones((3,3)),"hand",[],"active",np.random.default_rng(1)),0)
    def test_chronological(self):
        t=np.arange(3);self.assertEqual(a.choose(t,t,np.ones(3,bool),np.full((3,3),.5),np.ones((3,3)),"hand",[],"chronological",np.random.default_rng(1)),0)
    def test_budget_limits_and_disjoint(self):
        m=a.Autonomous(Source(),fixture(),40)
        self.assertLessEqual(m.labeled,40)
        u=[t for q in m.stage_trials.values() for t in q]
        self.assertEqual(len(u),len(set(u)));self.assertTrue(all(t>=16 for t in u))
        self.assertEqual(m.labeled,m.diagnosis_trials+m.confirmation_trials+m.train_trials)
    def test_budget_20(self):
        m=a.Autonomous(Source(),fixture(),20)
        self.assertLessEqual(m.labeled,20);self.assertLessEqual(m.train_trials,4)
    def test_budget_invalid(self):
        with self.assertRaises(ValueError):a.Autonomous(Source(),fixture(),41)
    def test_no_stage_support(self):
        z=fixture();z["y"][:]=1
        m=a.Autonomous(Source(),z)
        self.assertEqual(m.labeled,8);self.assertFalse(any(m.enabled.values()))
    def test_bad_reference_fallback(self):
        z=fixture();z["ref_ok"]=False;s=Source();m=a.Autonomous(s,z)
        np.testing.assert_array_equal(m.score(s,z),s.score(z))
    def test_shared_unchanged(self):
        s=Source();z=fixture();m0={k:v.copy() for k,v in s.means.items()};a.Autonomous(s,z)
        for k,v in m0.items():np.testing.assert_array_equal(v,s.means[k])
    def test_day2_labels_unused(self):
        z=fixture();s=Source();m=a.Autonomous(s,z);p=m.score(s,z)
        z["y"][:]=7;np.testing.assert_array_equal(p,m.score(s,z))
    def test_unknown_unqueried_labels_unused(self):
        z=fixture();s=Source();m=a.Autonomous(s,z)
        known=set(range(16))|{t for q in m.stage_trials.values() for t in q}
        zz=fixture();zz["y"][[i for i in range(80) if i not in known]]=7
        n=a.Autonomous(s,zz)
        self.assertEqual(m.stage_trials,n.stage_trials);self.assertEqual(m.enabled,n.enabled)
        np.testing.assert_allclose(m.score(s,z),n.score(s,z))
    def test_confirmation_never_fit(self):
        z=fixture();s=Source();m=a.Autonomous(s,z);zz=fixture();zz["y"][8:16]=7
        n=a.Autonomous(s,zz)
        self.assertEqual(m.stage_trials,n.stage_trials);self.assertFalse(any(n.enabled.values()))
    def test_stage_selector_missing_classes(self):
        z=fixture();z["y"][:]=np.resize([0,3],80);m=a.Autonomous(Source(),z)
        self.assertEqual(m.reasons["hand"],"diagnosis_missing_class")
        self.assertEqual(m.reasons["target"],"diagnosis_missing_class")
    def test_fit_requires_distinct_trials(self):
        s=Source();c=fixture(4)["c"]
        self.assertIsNone(a.fit_head(s,c,np.array([1,1,2,2]),np.full(4,.5),np.array([0,0,1,1]),"hand","bias_only"))
    def test_risk_missing_not_zero(self):
        r=dict(y=np.array([1,1]),base=np.array([-1,-1]))
        v=b.added_risk([r],[np.array([-1,2])])
        self.assertEqual(v["1->2"]["added"],1);self.assertIsNone(v["0->1"]["upper95_simultaneous_within_cohort"])
    def test_risk_per_person_not_windows(self):
        r=dict(y=np.array([0,0]),base=np.array([-1,-1]));v=b.added_risk([r],[np.array([1,1])])
        self.assertEqual(v["0->1"]["people_with_new_error"],1);self.assertEqual(v["0->1"]["added"],2)
    def test_no_risk_evidence_not_certainty(self):
        r=dict(y=np.array([0,0]),base=np.array([-1,-1]));v=b.added_risk([r],[np.array([-1,-1])])
        self.assertGreater(v["0->1"]["upper95_simultaneous_within_cohort"],.9)
    def test_cov_quality(self):
        x=np.random.default_rng(0).normal(size=(9,750));x[:,375:]=0
        c,q=d.cov(x,[0,375]);self.assertEqual(q.tolist(),[True,False]);self.assertTrue(np.isnan(c[1]).all())
    def test_cov_bad_window(self):
        with self.assertRaises(ValueError):d.cov(np.ones((9,375)),[1])
    def test_pooled_budget_and_no_double_count(self):
        m=a.Autonomous(Source(),fixture(),40,"pooled_active")
        self.assertLessEqual(m.labeled,40)
        u=[t for q in m.stage_trials.values() for t in q]
        self.assertEqual(len(u),len(set(u)));self.assertEqual(m.train_trials,len(u))
        self.assertTrue(all(n<=m.train_trials for n in m.fit_trials.values()))
    def test_pooled_confirmation_isolated(self):
        z=fixture();m=a.Autonomous(Source(),z,40,"pooled_active")
        z["y"][8:16]=7;n=a.Autonomous(Source(),z,40,"pooled_active")
        self.assertEqual(m.stage_trials,n.stage_trials);self.assertFalse(any(n.enabled.values()))
    def test_srm_requires_complete_record(self):
        with self.assertRaises(ValueError):rest.cov(np.zeros((9,100)))
    def test_external_cache_identity(self):
        self.assertEqual(d.DATASETS["pan"][2],14);self.assertEqual(d.DATASETS["polo"][2],6)

if __name__=="__main__":unittest.main()
