import unittest
import numpy as np
from neuroai.transfer_risk import (TRAIN,AUDIT,TEST,RUNS,THRESHOLDS,ALPHA,EXTERNAL_BUDGET,
    upper_binomial,fit_heads,scores,candidate,apply_add,additions,empirical_pass,select,audit,source_audit,external_decisions)
from neuroai.mi_dataset import URL

def row(group=0,truth=None):
    y=np.array([2,2,2,2,2,2] if truth is None else truth)
    n=len(y);a=np.tile([.1,.98],(n,1));t=np.tile([.1,.98,.2,.1],(n,1))
    return dict(ok=np.ones(n,bool),strata=np.zeros(n,int),base=np.full(n,-1,int),occupied=np.zeros(n,bool),
        source=a,pooled=a.copy(),trust=t,support=np.ones((n,4),int),truth=y,trial=np.arange(n)//2,group=group)

class TransferRiskTests(unittest.TestCase):
    def test_disjoint_people(self):
        groups=[set(TRAIN),set(AUDIT),set(TEST)]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        self.assertEqual(RUNS,(4,8,12))
        self.assertEqual(len(set.union(*groups)),36)
        self.assertTrue(all(s<50 for s in set.union(*groups)))
    def test_exact_zero_formula(self):
        self.assertAlmostEqual(upper_binomial(0,12,ALPHA),1-ALPHA**(1/12))
        self.assertGreater(upper_binomial(0,12,ALPHA),EXTERNAL_BUDGET)
    def test_bound_no_sample_and_all_errors(self):
        self.assertEqual(upper_binomial(0,0),1)
        self.assertEqual(upper_binomial(7,7),1)
    def test_bound_monotone(self):
        self.assertGreater(upper_binomial(2,10),upper_binomial(1,10))
        self.assertLess(upper_binomial(0,100),upper_binomial(0,10))
    def test_bound_bad_input(self):
        for k,n in [(1,0),(-1,3),(2.5,3)]:
            with self.assertRaises(ValueError):upper_binomial(k,n)
    def test_causal_no_first_window(self):
        r=row();hit=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],(.5,.5,.65))
        np.testing.assert_array_equal(hit,[False,True,True,True,True,True])
    def test_gap_and_stratum_reset(self):
        r=row();r["ok"][2]=False;r["strata"]=np.array([0,0,0,1,1])
        hit=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],(.5,.5,.65))
        np.testing.assert_array_equal(hit,[False,True,False,False,False,True])
    def test_never_overwrite_or_conflict(self):
        r=row();r["base"][1]=1;r["occupied"][2]=True
        hit=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],(.5,.5,.65))
        self.assertFalse(hit[1]);self.assertFalse(hit[2])
        self.assertEqual(apply_add(r["base"],hit)[1],1)
    def test_trust_must_agree(self):
        r=row();r["trust"][1:3,0]=1
        h=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],(.5,.5,.65))
        self.assertFalse(h[1:4].any())
    def test_dataset_specialist_must_agree(self):
        r=row();r["source"][1:3,0]=1
        h=candidate(r,r["base"],r["occupied"],r["source"],r["pooled"],r["trust"],r["support"],(.5,.5,.65))
        self.assertFalse(h[1:4].any())
    def test_add_raises_overwrite(self):
        with self.assertRaises(ValueError):apply_add(np.array([1,-1]),np.array([True,True]))
    def test_no_new_wrong_negative(self):
        r=row(0,[2,2,3,2,2,2]);z=additions([r,row(1)],(.5,.5,.65))
        self.assertEqual(z["wrong_by_condition_and_true"][0][3],1)
        self.assertFalse(empirical_pass(z))
    def test_rest_guard(self):
        z=additions([row(0),row(1),row(3,[-1]*6)],(.5,.5,.65))
        self.assertEqual(z["rest_false"],5);self.assertFalse(empirical_pass(z))
    def test_two_conditions_two_distinct_trials(self):
        self.assertTrue(empirical_pass(additions([row(0),row(1)],(.5,.5,.65))))
        self.assertFalse(empirical_pass(additions([row(0)],(.5,.5,.65))))
        r=row();r["trial"][:]=0;r2=row(1);r2["trial"][:]=0
        self.assertFalse(empirical_pass(additions([r,r2],(.5,.5,.65))))
    def test_unknown_not_correct(self):
        z=additions([row(0,[-1]*6)],(.5,.5,.65))
        self.assertEqual(z["unknown_additions"],5);self.assertEqual(sum(z["correct"]),0)
    def test_selection_and_independent_audit(self):
        k,z=select([row(0),row(1)])
        self.assertIsNotNone(k);self.assertTrue(empirical_pass(z))
        bounds={str(q):dict(passed=False) for q in THRESHOLDS}
        p=audit([row(0),row(1)],k,bounds)
        self.assertTrue(p["empirical"]);self.assertFalse(p["stat"])
        p=audit([row(0,[2,2,1,2,2,2]),row(1)],k,bounds)
        self.assertFalse(p["empirical"]);self.assertFalse(p["stat"])
    def test_statistical_screen_pass_requires_empirical(self):
        bounds={str(q):dict(passed=True) for q in THRESHOLDS}
        self.assertTrue(audit([row(0),row(1)],(.5,.5,.65),bounds)["stat"])
        self.assertFalse(audit([row(0)],(.5,.5,.65),bounds)["stat"])
        self.assertFalse(audit([],None,bounds)["stat"])
    def test_fit_source_and_scores(self):
        rng=np.random.default_rng(27);y=np.repeat([0,1,2],20);x=rng.normal(size=(60,4));x[:,0]+=y*2
        m=fit_heads([(x,y)],[1.]);out=scores(m,x,np.ones(60,bool))
        self.assertEqual(out.shape,(60,2));self.assertTrue(np.isfinite(out).all())
        self.assertGreater(out[y==2,1].mean(),out[y==0,1].mean())
        self.assertEqual(scores(m,x[:0],np.zeros(3,bool)).sum(),0)
    def test_alignment_mismatch(self):
        with self.assertRaises(ValueError):scores([],np.zeros((1,2)),np.ones(2,bool))
    def test_external_threshold_ties_reject(self):
        np.testing.assert_array_equal(external_decisions(np.array([[.5,.5],[.8,.2],[.1,.7],[.1,.2]]),.7),[-1,1,2,-1])
    def test_audit_subject_unit_not_windows(self):
        class Dummy:
            def predict_proba(self,x):
                p=np.full(len(x),self.p);return np.column_stack([1-p,p])
            def __init__(self,p):self.p=p
        records=[]
        for s in (1,2):
            for _ in range(3):
                records.append(dict(person=s,truth=np.array([0,1,2]*100),ok=np.ones(300,bool),hand=np.zeros((300,2))))
        a=source_audit(records,(Dummy(.1),Dummy(.9)))
        self.assertEqual(a["0.7"]["by_true"]["0"]["people"],2)
        self.assertEqual(a["0.7"]["by_true"]["0"]["people_with_false_right"],2)
        self.assertFalse(a["0.95"]["passed"])
if __name__=="__main__":unittest.main()
