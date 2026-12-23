import unittest
import numpy as np
from neuroai import fewshot_personal as m
from neuroai import fewshot_benchmark as b
from neuroai import fewshot_wang_data as wd
from neuroai import cross_day as cd
from neuroai import rhythm_features as rf

def cov(n):
    a=np.broadcast_to(np.eye(cd.N),(n,2,len(cd.BANDS),cd.N,cd.N)).copy()
    a[::2,...,4,4]*=1.5;a[1::2,...,6,6]*=1.5
    return a
def fixture(n=50):
    return dict(domain="x",p=1,day=1,c=cov(n),y=np.tile([1,2],n//2),trial=np.arange(n),ok=np.ones(n,bool),
                ref=np.broadcast_to(np.eye(cd.N),(4,9,9)).copy(),ref_ok=True)
class FakeSource:
    def __init__(self):
        self.means={k:np.broadcast_to(np.eye(cd.N)/cd.N,(2,4,9,9)).copy() for k in m.STAGES}
        self.filters={k:m.filters(v) for k,v in self.means.items()}
    def score(self,z):
        return np.tile([.8,.5,.7],(len(z["y"]),1))
class FewShotTests(unittest.TestCase):
    def test_exact_budgets(self):
        trial=np.arange(60)
        for n in m.BUDGETS:self.assertEqual(m.select_trials(trial,n).sum(),n)
    def test_whole_trial_labels(self):
        self.assertEqual(m.select_trials(np.repeat(np.arange(60),2),5).sum(),10)
    def test_no_unknown_budget(self):
        with self.assertRaises(ValueError):m.select_trials(np.arange(10),3)
    def test_no_replacing_bad_trial(self):
        z=fixture();z["ok"][:4]=False
        f=m.Personal(FakeSource(),z,5,"personal_spatial")
        self.assertEqual(f.labeled,5);self.assertEqual(f.good_trials,1);self.assertFalse(f.enabled["hand"])
    def test_zero_budget_matches(self):
        z=fixture();s=FakeSource();f=m.Personal(s,z,0,"personal_spatial")
        np.testing.assert_array_equal(f.score(s,z),s.score(z))
    def test_missing_rest_and_other_fallback(self):
        z=fixture();s=FakeSource();f=m.Personal(s,z,10,"personal_spatial")
        self.assertFalse(f.enabled["motion"]);self.assertFalse(f.enabled["target"]);self.assertTrue(f.enabled["hand"])
    def test_tongue_not_hand(self):
        y=np.array([0,1,2,3,7])
        q,l=m.stage_labels(y,"hand");np.testing.assert_array_equal(q,[0,1,1,0,0])
        q,l=m.stage_labels(y,"target");np.testing.assert_array_equal(l,[0,1,1,0,0])
    def test_future_calibration_labels_unused(self):
        z=fixture();s=FakeSource();a=m.Personal(s,z,10,"personal_spatial")
        z["y"][10:]=7;z["c"][10:]*=100;g=m.Personal(s,z,10,"personal_spatial")
        np.testing.assert_allclose(a.heads["hand"].beta,g.heads["hand"].beta)
        np.testing.assert_allclose(a.filters["hand"],g.filters["hand"])
    def test_scoring_labels_unused(self):
        z=fixture();s=FakeSource();a=m.Personal(s,z,10,"personal_spatial")
        q=fixture();before=a.score(s,q);q["y"][:]=7
        np.testing.assert_allclose(a.score(s,q),before)
    def test_missing_reference_disables(self):
        z=fixture();z["ref_ok"]=False;a=m.Personal(FakeSource(),z,40,"personal_spatial")
        self.assertFalse(any(a.enabled.values()))
    def test_csp_dimensions(self):
        c=cov(5);pair=np.broadcast_to(np.eye(9),(2,4,9,9))
        w=m.filters(pair);self.assertEqual(w.shape,(4,9,4))
        self.assertEqual(m.project_csp(c,w,"hand").shape,(5,36));self.assertEqual(m.project_csp(c,w,"motion").shape,(5,108))
    def test_csp_shrink_missing_class(self):
        c=cov(5);y=np.ones(5,int);pair=np.broadcast_to(np.eye(9)/9,(2,4,9,9))
        a=m.personal_means(pair,c,y,"hand");np.testing.assert_allclose(a[1],pair[1])
    def test_csp_shrink_spd(self):
        c=cov(6);y=np.array([1,2,1,2,1,2]);pair=np.broadcast_to(np.eye(9)/9,(2,4,9,9))
        a=m.personal_means(pair,c,y,"hand");self.assertTrue((np.linalg.eigvalsh(a)>0).all())
    def test_residual_finite(self):
        x=np.arange(40).reshape(10,4)/20;y=np.arange(10)%2;p=np.full(10,.5)
        r=m.Residual(x,y,p,"shared_residual");self.assertTrue(r.enabled)
        a=r.score(x,p);self.assertTrue(((a>0)&(a<1)).all())
    def test_residual_missing_class(self):
        x=np.zeros((5,3));p=np.full(5,.6);r=m.Residual(x,np.ones(5,bool),p,"shared_residual")
        self.assertFalse(r.enabled);np.testing.assert_array_equal(r.score(x,p),p)
    def test_bias_ranking_preserved(self):
        x=np.ones((6,2));p=np.linspace(.2,.8,6);y=np.arange(6)%2
        r=m.Residual(x,y,p,"bias_only");np.testing.assert_array_equal(np.argsort(r.score(x,p)),np.argsort(p))
    def test_stage_validation_requires_internal_support(self):
        z=fixture();source=FakeSource();sel=m.select_trials(z["trial"],5)
        f=m.Personal(source,z,5,m.EXPLORATORY);self.assertFalse(f.enabled["hand"])
    def test_validated_fallback_on_no_rest(self):
        z=fixture();f=m.Personal(FakeSource(),z,40,m.EXPLORATORY);self.assertFalse(f.enabled["motion"])
    def test_wang_dates(self):
        self.assertEqual(wd.EARLY,20);self.assertEqual(len(rf.WANG_CHANNELS),62)
        self.assertEqual(rf.WANG_LABEL[3],7)
class RiskTests(unittest.TestCase):
    def r(self,y,base=-1,ok=True):
        return dict(y=np.array([y]),ok=np.array([ok]),base=np.array([base]),stable=np.array([[.95,.95,.95]]),verify=np.ones((1,2)))
    def test_never_flip(self):
        np.testing.assert_array_equal(b.candidate(self.r(1,1),(.7,.7,.5,.5)),[1])
    def test_never_bypass_quality(self):
        np.testing.assert_array_equal(b.candidate(self.r(2,-1,False),(.7,.7,.5,.5)),[-1])
    def test_unknown_tongue_class_independent(self):
        d=b.changes([self.r(7)],(.7,.7,.5,.5));self.assertEqual(d["7->2"]["added"],1);self.assertFalse(b.eligible(d))
    def test_strict_gain(self):
        self.assertTrue(b.eligible(b.changes([self.r(2)],(.7,.7,.5,.5))))
    def test_zero_gain_fails(self):
        self.assertFalse(b.eligible(b.changes([self.r(2,2)],(.7,.7,.5,.5))))
    def test_source_exclusion(self):
        self.assertFalse(set(b.CAL)&set(b.DEV));self.assertFalse(set(b.CAL)&set(b.AUDIT));self.assertFalse(set(b.DEV)&set(b.AUDIT))
    def test_paired_hand_equal(self):
        r=dict(domain="x",person=1,y=np.array([1,2]),ok=np.ones(2,bool),stable=np.array([[.9,.2,.8],[.9,.8,.8]]))
        a=b.paired_hand([r],[r]);self.assertEqual(a["median"],0.);self.assertEqual(a["lower"],0.)
    def test_minimum_hindsight(self):
        r=dict(y=np.array([1,2]),ok=np.ones(2,bool),stable=np.array([[.9,.2,.8],[.9,.8,.8]]))
        a={"shared_0":[r]}
        for n in m.BUDGETS[1:]:a[f"personal_spatial_{n}"]=[r]
        self.assertEqual(b.minimum(a)["first_budget"]["0"],1)
if __name__=="__main__":unittest.main()
