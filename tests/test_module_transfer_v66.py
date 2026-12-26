import unittest
import numpy as np
from neuroai import module_transfer as m
from neuroai import module_transfer_benchmark as b
from neuroai import cognitive_evidence as c
from neuroai import module_transfer_supplement as u

class ModuleTransferTests(unittest.TestCase):
    def features(self,n=12):
        rng=np.random.default_rng(66);x=rng.normal(0,10,(n,len(m.CHANNELS),250))
        return x
    def row(self,n=120):
        rng=np.random.default_rng(8);z=m.features(self.features(n),m.CHANNELS,250)
        y=np.repeat([0,1,2],n//3)
        for k in m.GROUPS:
            z[k]+=rng.normal(0,.2,z[k].shape)
            z[k][:,0]+=(y==2)*1.5
        z.update(y=y,kind=np.where(y>0,"hand","rest"),trial=np.repeat(np.arange(n//4),4),
                 record=np.full(n,"mi-1-1"),domain=np.full(n,"mi"),person=np.ones(n,int),session=np.ones(n,int))
        return z
    def test_independent_quality(self):
        x=self.features();x[0,m.CHANNELS.index("O1")]=0
        x[1,m.CHANNELS.index("Cz")]=0
        x[2,m.CHANNELS.index("C3")]=0
        x[3,m.CHANNELS.index("F3")]=0
        r=m.features(x,m.CHANNELS,250)
        self.assertFalse(r["q_cognitive"][0]);self.assertTrue(r["q_lite"][0]);self.assertTrue(r["q_direction"][0])
        self.assertFalse(r["q_motor"][1]);self.assertTrue(r["q_pair"][1]);self.assertTrue(r["q_direction"][1])
        self.assertFalse(r["q_direction"][2]);self.assertTrue(r["q_cognitive"][2])
        self.assertFalse(r["q_lite"][3]);self.assertTrue(r["q_motor"][3])
    def test_missing_physical_channel(self):
        x=self.features();i=m.CHANNELS.index("O1")
        r=m.features(np.delete(x,i,axis=1),tuple(k for k in m.CHANNELS if k!="O1"),250)
        self.assertFalse(r["q_cognitive"].any());self.assertTrue(r["q_lite"].all());self.assertTrue(np.isnan(r["cognitive"]).any())
    def test_invalid_shape(self):
        with self.assertRaises(ValueError):m.features(self.features(),m.CHANNELS,128)
    def test_nested_trial_quota_and_no_quality_selection(self):
        r=self.row();a=m.chosen_trials(r,5);z=m.chosen_trials(r,10);g=m.chosen_trials(r,20)
        self.assertEqual([len(a),len(z),len(g)],[5,10,20])
        self.assertTrue(set(a)<=set(z)<=set(g));self.assertEqual([sum(k==v for _,k in a) for v in (1,2)],[3,2])
        r["q_direction"][:]=False;self.assertEqual(m.chosen_trials(r,5),a)
    def test_profile_fallback_and_no_other_head_change(self):
        r=self.row();s=m.Study().fit(r);a,au=s.scores(r);b,bu=s.scores(r,r,5)
        self.assertEqual(bu["usable"],[3,2])
        for k in ("motor","pair","cognitive","lite"):np.testing.assert_array_equal(a[k],b[k])
        self.assertFalse(np.allclose(a["direction"],b["direction"]))
        r2={k:v.copy() for k,v in r.items()};r2["q_direction"][r2["y"]==2]=False
        p,au=m.profile(s.heads["direction"],r2,5);self.assertIsNone(p)
    def test_low_weights_preserved(self):
        r=self.row();s=m.Study().fit(r)
        for k,h in s.heads.items():
            self.assertTrue(np.all(h.weight[m.low_indices(k)]>=m.FLOOR))
            np.testing.assert_array_equal(s.retained[k].weight,np.ones_like(h.weight))
    def test_cognition_never_missing_passes(self):
        s=dict(motor=np.array([.9,np.nan,.9,.9]),pair=np.array([.9,.9,.9,.9]),direction=np.array([.9,.9,.9,np.nan]),
            cognitive=np.array([np.nan,.9,np.nan,.9]),lite=np.array([.9,.9,np.nan,.9]))
        np.testing.assert_array_equal(m.command(s),[0,0,0,0]);np.testing.assert_array_equal(m.command(s,True),[2,2,0,0])
    def test_rescue_baseline_immutable(self):
        np.testing.assert_array_equal(m.rescue([1,2,0,0],[2,0,1,0]),[1,2,1,0])
    def test_full_denominator_and_paired_errors(self):
        r=self.row();p=np.zeros(len(r["y"]),int);q=p.copy()
        q[0]=1;bad=m.compare(r,p,q);self.assertEqual(bad["new_errors"],1);self.assertFalse(bad["pass_risk"])
        q=p.copy();q[r["y"]==1]=1;good=m.compare(r,p,q);self.assertTrue(good["pass_risk"])
        self.assertEqual(good["candidate"]["hand"],[40,40]);self.assertEqual(good["candidate"]["trial_n"],[10,10])
        self.assertEqual(good["candidate"]["trial_correct"],[10,0])
    def test_trial_three_agreed_no_conflict(self):
        r=self.row();p=np.zeros(120,int);p[40:43]=1
        self.assertEqual(m.metrics(r,p)["trial_correct"],[1,0])
        p[43]=2;self.assertEqual(m.metrics(r,p)["trial_correct"],[0,0])
    def test_independent_freeze_required(self):
        result={"rescue_5:0.60":dict(pass_risk=True,gained_correct=2)}
        check={"rescue_5:0.60":dict(pass_risk=False)}
        self.assertEqual(b.freeze(result,check)["selected"],"strict")
        self.assertEqual(b.freeze(result,result)["selected"],"rescue_5:0.60")
    def test_independent_witness_requires_every_evidence(self):
        s=dict(motor=np.array([.58,np.nan,.58,.58]),pair=np.array([.6,.6,.6,.6]),
            direction=np.array([.61,.39,.61,np.nan]),cognitive=np.array([.55,.55,np.nan,.55]),lite=np.array([.55,.55,np.nan,.55]))
        np.testing.assert_array_equal(u.witness(s,.55,.55,.50),[2,1,0,0])
    def test_supplement_new_people_disjoint(self):
        self.assertFalse(set(u.PEOPLE)&(set(b.HELD_PEOPLE)|{103,104}))
        self.assertEqual(len(u.GRID),192)
    def test_auc_direction_conditional(self):
        self.assertEqual(u.auc(np.array([False,True,True,False]),np.array([.1,.9,.8,.2])),1.)
        self.assertIsNone(u.auc(np.array([True]),np.array([.1])))
    def test_partitions(self):
        fit={p for t,p,s in b.FIT};self.assertFalse(fit & {7,8,25})
        self.assertFalse(set(b.CAL_RUNS)&set(b.TEST_RUNS))
        self.assertFalse(set(b.HELD_PEOPLE)&{103,104})
        self.assertLess(max(b.CAL_RUNS),min(b.TEST_RUNS))

if __name__=="__main__":unittest.main()
