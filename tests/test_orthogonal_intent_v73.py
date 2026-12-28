import unittest
import numpy as np
from neuroai import orthogonal_intent as oi, independent_intent_data as dd
from neuroai.orthogonal_intent_data import trials, verify_annotations
from neuroai.independent_intent_benchmark import split

def example(seed=3,person=1):
    g=np.random.default_rng(seed);n=120
    labels=np.tile(np.repeat([0,1],30),2);record=np.repeat(["a","b"],60);phase=np.zeros(n,int)
    nuisance=g.normal(size=(n,4,5));common=nuisance[:,0:1]*1.8
    brain=np.broadcast_to(common,(n,3,5)).copy()+.3*g.normal(size=(n,3,5))
    brain[labels==1,:,1]-=1.
    p=np.concatenate([brain,nuisance],axis=1);ref=g.normal(size=p.shape)
    return dd.make_rows(p,ref,ref.copy(),labels,np.where(labels,"hand","idle"),np.arange(n),phase,
        person,0,record,np.tile(np.arange(60)/60,2),"lowcost",np.repeat([0,2],60))

class OrthogonalIntentTests(unittest.TestCase):
    def test_gain_invariance(self):
        r=example();z=oi.sensor_features(r,"shape_erd")
        offset=np.random.default_rng(1).normal(size=(1,7,1))
        r["power"]+=offset;r["reference"]+=offset
        np.testing.assert_allclose(z,oi.sensor_features(r,"shape_erd"),atol=1e-12)
    def test_missing_reference_not_imputed(self):
        r=example();r["reference"][0]=np.nan
        self.assertTrue(np.isfinite(oi.sensor_features(r,"shape")[0]).all())
        self.assertTrue(np.isnan(oi.sensor_features(r,"shape_erd")[0]).any())
    def test_projection_learns_only_negative_amplitude(self):
        a=example();p=oi.Projector("orth_shape").fit(a)
        a["power"][a["y"]==1]+=40
        q=oi.Projector("orth_shape").fit(a)
        np.testing.assert_allclose(p.B,q.B)
    def test_known_nuisance_reduction(self):
        train=example(2);test=example(9,2)
        p=oi.Projector("orth_shape").fit(train)
        dep=oi.nuisance_dependence(test,p)
        self.assertLess(dep["after"],dep["before"])
    def test_erd_preservation_reports_five_physical_bands(self):
        train=example(2);test=example(9,2)
        p=oi.Projector("orth_erd").fit(train)
        a=oi.erd_preservation(test,p)
        self.assertTrue(a["available"]);self.assertEqual(len(a["before"]),5);self.assertEqual(len(a["after"]),5)
        self.assertFalse(oi.erd_preservation(test,oi.Projector("orth_shape").fit(train))["available"])
    def test_shared_frozen_after_personalization(self):
        h=oi.Detector("orth_shape").fit(example(1));saved=h.dump()
        profile,counts=h.adapt(example(9),5)
        self.assertIsNotNone(profile);self.assertEqual(counts,[5,5]);self.assertEqual(saved,h.dump())
    def test_budget_zero(self):
        h=oi.Detector("shape").fit(example())
        v,c=h.adapt(example(4),0);self.assertIsNone(v);self.assertEqual(c,[0,0])
    def test_invalid_first_trials_not_replaced(self):
        r=example();x=np.ones((len(r["y"]),2));x[:5]=np.nan
        _,_,c=oi.trial_means(r,x,r["y"],5)
        self.assertEqual(c,[0,5])
    def test_trial_mean_not_window_count(self):
        r=example();r["trial"]//=3;x=np.ones((len(r["y"]),2))
        _,_,c=oi.trial_means(r,x,r["y"],5)
        self.assertEqual(c,[5,5])
    def test_split_calibration_records_disjoint(self):
        a,b=split(example());self.assertFalse(set(a["record"])&set(b["record"]))
    def test_gate_no_identical_randomized_dataset(self):
        m=lambda a:dict(auc=a,people=3,coverage=1.,person_auc={str(i):a for i in range(3)})
        dep=dict(before=.5,after=.1,people=3,reduced=3)
        g=oi.gate({"model":m(.85),"control":m(.5)},"model",["control"],dep)
        self.assertTrue(g["discrimination"]);self.assertFalse(g["qualified"])
        g=oi.gate({"model":m(.85),"control":m(.05)},"model",["control"],dep,True)
        self.assertFalse(g["qualified"])
    def test_gate_requires_nuisance_reduction(self):
        m=lambda a:dict(auc=a,people=3,coverage=1.,person_auc={str(i):a for i in range(3)})
        dep=dict(before=.3,after=.4,people=3,reduced=0)
        self.assertFalse(oi.gate({"m":m(.85),"c":m(.5)},"m",["c"],dep,True)["qualified"])
    def test_blocked_events_dedup_and_pure_state(self):
        rows=[]
        for i in range(60):
            y=i<30;rows.append(dict(onset=str(i),duration="1",trial_type="MI" if y else "MO",value="A22" if y else "A11"))
        rows.insert(1,rows[0].copy());a=trials(rows,1000,61000)
        self.assertEqual(len(a),60);self.assertEqual(len(np.unique(a[:,2])),2);self.assertTrue((np.diff(a[:,0])>=1000).all())
    def test_basketball_raw_annotation_clock(self):
        r=[dict(onset="1",duration="1",trial_type="MI",value="A22")]
        self.assertEqual(verify_annotations(r,[1.001],["A22"],1000)[0]["onset"],"1.001")
        with self.assertRaises(ValueError):verify_annotations(r,[1.01],["A22"],1000)
        with self.assertRaises(ValueError):verify_annotations(r,[1],["A11"],1000)
    def test_basketball_label_mismatch(self):
        with self.assertRaises(ValueError):trials([dict(onset="0",duration="1",trial_type="MI",value="A11")],1000,2000)

if __name__=="__main__":unittest.main()
