"""Synthetic test fixtures: no evidence about real EEG performance."""
import unittest
import numpy as np
from neuroai import stability as st,stability_benchmark as sb,stability_data as sd,personal_reliability as pr
from neuroai.conditional_intent_data import valid_trials

def sample(n=50,day=1,person=1,invalid=False):
    y=np.repeat(np.tile([0,1],n),2);t=np.repeat(np.arange(n*2),2);r=np.random.default_rng(50+day)
    x=np.c_[2*y-1+r.normal(0,.15,len(y)),r.normal(size=len(y))]
    if invalid:x[:]=np.nan
    return dict(y=y,record=np.full(len(y),f"day{day}"),trial=t,person=np.full(len(y),person),
        domain=np.full(len(y),"cmx"),task=np.where(y==0,"OSA",np.where(t%4==1,"MI","MIOSA")),
        session=np.full(len(y),day),run=np.zeros(len(y),int),x=x)
class Base:
    coef=np.zeros(2);bias=0.
    def vectors(self,r):return r["x"]

class StabilityTests(unittest.TestCase):
    def test_folds_whole_trials(self):
        r=sample();m,_,_=pr.trial_budget(r,10);f=st.folds(r,m)
        for k in np.unique(r["trial"]):
            self.assertEqual(len(set(f[r["trial"]==k])),1)
        self.assertEqual(set(r["y"][f==0]),{0,1});self.assertEqual(set(r["y"][f==1]),{0,1})
    def test_agreement_ignores_opposite(self):
        np.testing.assert_allclose(st.agreement(np.array([1.,1.,0.]),np.array([2.,-2.,2.])),[2/3,0,0])
    def test_agreement_unavailable(self):self.assertIsNone(st.agreement(None,np.ones(2)))
    def test_fit_budget_missing(self):
        r=sample(8);p,m=st.fit_profile(r,r["x"],np.zeros(3),10,"plain")
        self.assertIsNone(p);self.assertEqual(m["annotated"],[8,8])
    def test_invalid_trials_counted(self):
        r=sample(invalid=True);p,m=st.fit_profile(r,r["x"],np.zeros(3),10,"stable")
        self.assertIsNone(p);self.assertEqual(m["annotated"],[10,10]);self.assertEqual(m["usable"],[0,0])
    def test_date_requires_anchor(self):
        r=sample();p,m=st.fit_profile(r,r["x"],np.zeros(3),10,"date_stable")
        self.assertIsNone(p)
    def test_date_anchor_fit(self):
        r=sample();p,m=st.fit_profile(r,r["x"],np.zeros(3),10,"date_stable",np.array([2.,0.]))
        self.assertIsNotNone(p);self.assertEqual(m["usable"],[10,10])
    def test_date_penalty_stronger_for_reversed_effect(self):
        r=sample();q,_,_=pr.trial_budget(r,20)
        a=st.effect(r,r["x"],q);p=st.penalty(r,r["x"],q,False,a);b=st.penalty(r,r["x"],q,False,-a)
        self.assertTrue(np.all(p[:-1]<=b[:-1]));self.assertLess(p[0],b[0])
    def test_profile_monotonic_on_windows(self):
        x=np.array([[-1],[0],[2],[np.nan]]);p=st.Profile(np.array([1.,0.]),.3,1.).score(x)
        self.assertTrue(np.all(np.diff(p[:3])>0));self.assertTrue(np.isnan(p[-1]))
    def test_monitor_distinct_trials_and_cost(self):
        r=sample(day=2);q,_,_=pr.trial_budget(r,5);ae,m,ann,v=st.monitor_partition(r,Base())
        self.assertEqual(ann,[5,5]);self.assertEqual(v,[10,10]);self.assertEqual(len(m["y"]),40)
        self.assertFalse(set(r["trial"][q])&set(m["trial"]));self.assertIsNotNone(ae)
    def test_monitor_insufficient(self):
        r=sample(8,day=2);_,m,ann,v=st.monitor_partition(r,Base());self.assertEqual(v,[3,3])
    def test_invalid_monitor_fallback(self):
        r=sample();p,m=st.selection(r,sample(day=2,invalid=True),Base())
        self.assertEqual(m["selected_mode"],"shared");self.assertEqual(m["reason"],"monitor_unavailable")
    def test_selection_budget_bounded(self):
        r=sample();p,m=st.selection(r,sample(day=2),Base())
        self.assertIn(m["selected_budget"],(0,*st.BUDGETS));self.assertEqual(m["anchor_annotated"],[5,5])
        self.assertEqual(m["monitor_annotated"],[10,10]);self.assertLessEqual(max(m["train_spent"]),40)
    def test_selection_rejects_overlap(self):
        with self.assertRaises(ValueError):st.selection(sample(),sample(),Base())
    def test_split_chronology(self):
        st.check_three(sample(),sample(day=2),sample(day=3))
        with self.assertRaises(ValueError):st.check_three(sample(day=3),sample(day=2),sample(),)
    def test_mismatched_identity(self):
        with self.assertRaises(ValueError):st.check_three(sample(),sample(day=2,person=2),sample(day=3))
    def test_metrics_balanced(self):
        r=sample();m=st.metrics(r,r["y"]*.8+.1);self.assertAlmostEqual(m["auc"],1.);self.assertAlmostEqual(m["brier"],.01)
    def test_metrics_missing_class(self):
        r=sample();p=np.where(r["y"]==0,np.nan,.9);self.assertIsNone(st.metrics(r,p)["auc"])
    def test_adequacy_rejects_added_false_rate(self):
        a=dict(auc=.9,brier=.1,false_positive=.3,counts=[10,10])
        b=dict(auc=.5,brier=.25,false_positive=.2,counts=[10,10])
        self.assertFalse(st.adequate(a,b))
    def test_label_counts_no_netting(self):
        m=sb.label_counts(np.array([0,0,1,1]),[True,False,True,False],[False,True,False,True])
        self.assertEqual(m["newly_negative"],1);self.assertEqual(m["removed_negative"],1);self.assertEqual(m["lost_positive"],1)
    def test_cutoff_requires_negative_support(self):
        r=sample(2);a=dict(r=r,legacy=np.zeros(len(r["y"]),bool),scores={"adaptive":np.ones(len(r["y"]))})
        self.assertEqual(sb.choose_additive([a]),(None,[]))
    def test_cutoff_no_new_errors(self):
        rows=[]
        for p in (1,2):
            r=sample(person=p);rows.append(dict(r=r,legacy=np.zeros(len(r["y"]),bool),scores={"adaptive":np.where(r["y"]==1,.9,.25)}))
        c,g=sb.choose_additive(rows);self.assertGreater(c["new_positive"],0);self.assertEqual(c["new_negative"],0)
    def test_2d_annotation_classes(self):
        lat=1+np.arange(25)*4000;dur=np.full(25,1000);target=1+np.arange(25)%4
        _,q=valid_trials(lat,dur,target,100000,1000,(1,2,3,4));self.assertEqual(q.sum(),24)
        with self.assertRaises(ValueError):valid_trials(lat,dur,target,100000,1000)
    def test_three_date_manifest_counts(self):
        self.assertEqual(len(sd.tasks("forenzo2d")),45);self.assertEqual(len(sd.tasks("cmx")),30)

if __name__=="__main__":unittest.main()
