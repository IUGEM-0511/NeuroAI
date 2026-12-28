import unittest
import numpy as np
from neuroai import spatial_contrast as sc,spatial_contrast_data as sd,spatial_contrast_benchmark as b
from neuroai.cognitive_evidence import subset

def rows(seed=71, domain="scherer", person=1, day=0):
    rng=np.random.default_rng(seed)
    kinds=("right","feet","word","subtraction","navigation") if domain=="scherer" else ("left","right","feet")
    tasks=np.repeat(np.tile(np.repeat(kinds,5),3),4); n=len(tasks)
    tr=np.repeat(np.arange(n//4),4);ph=np.tile(np.arange(4),n//4)
    batch=tr//(len(kinds)*5); rec=np.array([f"{domain}-{person}-{day}-{k}" for k in batch])
    r=dict(task=tasks,y=np.where(tasks=="right",2,np.where(tasks=="left",1,0)),kind=np.where(np.isin(tasks,["right","left"]),"hand",tasks),
        trial=tr,phase=ph,record=rec,batch=rec.copy(),person=np.full(n,person),domain=np.full(n,domain),session=np.full(n,day),
        start=tr*12+ph,slot=(tr%(len(kinds)*5))/(len(kinds)*5),posterior=rng.normal(0,1,(n,24)),cue_phase=np.full(n,"test"))
    for k in ("current","reference","previous","previous2","post"):r[k]=rng.normal(0,.2,(n,12,5))
    r["refdiff"]=abs(rng.normal(.10,.025,(n,12,5)))
    r["current"][tasks=="right",3,1]-=.7;r["current"][tasks=="left",5,1]-=.7;r["current"][tasks=="feet",4,1]-=.7
    return r

class SpatialContrastTests(unittest.TestCase):
    def test_central_common_mode_invariant(self):
        r=rows();x=r["current"];common=np.random.default_rng(4).normal(size=(len(x),1,5))
        np.testing.assert_allclose(sc.central_contrasts(x),sc.central_contrasts(x+common))
        np.testing.assert_allclose(sc.local_contrasts(x),sc.local_contrasts(x+common))
    def test_lateral_and_midline_contrast_physiology(self):
        x=np.zeros((3,12,5));x[0,3,1]=-1;x[1,5,1]=-1;x[2,4,1]=-1
        out=sc.central_contrasts(x)
        np.testing.assert_array_equal(out[:,1],[-1,1,0])
        self.assertEqual(out[2,6],-1)
    def test_signal_features_do_not_use_metadata_labels_or_future(self):
        r=rows();alter=dict(r,task=np.full(len(r["task"]),"word"),phase=r["phase"]+10,slot=r["slot"]+8,post=r["post"]+200,record=np.full(len(r["task"]),"fake"))
        for mode in sc.MODES:np.testing.assert_allclose(sc.features(r,mode),sc.features(alter,mode))
    def test_baseline_is_not_in_absolute_contrast(self):
        r=rows();a=sc.features(r,"contrast");r["reference"][:]=np.nan
        np.testing.assert_allclose(sc.features(r,"contrast"),a)
        self.assertTrue(np.isnan(sc.features(r,"relative")).all())
    def test_metadata_only_ignores_task(self):
        r=rows();a=sc.features(r,"metadata");r["task"][:]="word";r["current"][:]=np.nan
        np.testing.assert_allclose(a,sc.features(r,"metadata"))
    def test_whole_trial_permutations_preserve_each_batch(self):
        r=rows();s=sc.permute(r,sc.SEEDS[0])
        self.assertFalse(np.array_equal(r["task"],s["task"]))
        for key in np.unique(r["batch"]):
            q=r["batch"]==key
            np.testing.assert_array_equal(np.sort(r["task"][q]),np.sort(s["task"][q]))
        for i in np.unique(r["trial"]): self.assertEqual(len(np.unique(s["task"][r["trial"]==i])),1)
    def test_batch_integrity_and_partial_recording(self):
        t=np.r_[np.arange(15)*2500,50000+np.arange(14)*2500]
        y=np.r_[np.tile([1,2,3],5),np.tile([1,2,3],4),1,2]
        with self.assertRaises(ValueError):sd.batch_indices(t,250,20,15,y,{1:5,2:5,3:5})
        z=sd.batch_indices(t,250,20,15,y,{1:5,2:5,3:5},allow_partial=True)
        np.testing.assert_array_equal(np.bincount(z),[15,14])
    def test_matched_not_pooled_batch(self):
        r=rows();_,y=sc.eligibility(r,"right")
        # Each batch has both classes. A constant score within batch is chance.
        score=r["trial"]//25
        a=sc.audit(r,{"s":score},"right")
        self.assertAlmostEqual(a["auc"]["s"],.5)
        self.assertEqual(a["strata"],12)
    def test_unsupported_both_classes_no_auc(self):
        r=rows();a=sc.audit(r,{"s":np.ones(len(r["y"]))},"left")
        self.assertIsNone(a["auc"]["s"])
        self.assertFalse(sc.gate(a,real="s",controls=()))
    def test_common_finite_support_and_gate_fail(self):
        r=rows();_,y=sc.eligibility(r,"right");s=y.astype(float)
        pre=s.copy();pre[:100]=np.nan
        a=sc.audit(r,{"selected":s,"pre":pre},"right")
        self.assertEqual(a["finite_common"],len(y)-100)
        self.assertFalse(sc.gate(a,controls=("pre",)))
    def test_gate_compares_each_date_and_requires_coverage(self):
        r=rows();_,y=sc.eligibility(r,"right");control=np.zeros(len(y))
        a=sc.audit(r,{"selected":y.astype(float),"pre":control},"right")
        self.assertTrue(sc.gate(a,controls=("pre",)))
        a["date_details"][0]["coverage"]=[.7,1]
        self.assertFalse(sc.gate(a,controls=("pre",)))
    def test_profile_is_trial_budget_and_restore(self):
        r=rows();h=sc.Head("right","local").fit(r);a,count=h.profile(r)
        self.assertIsNotNone(a);self.assertEqual(count["chosen"],[10,10]);self.assertEqual(count["usable"],[10,10])
        k=sc.Head.restore("right","local",h.dump())
        np.testing.assert_allclose(h.predict(r),k.predict(r),atol=1e-12)
        np.testing.assert_allclose(h.predict(r,r),k.predict(r,r),atol=1e-12)
    def test_personal_missing_class_abstains(self):
        r=rows();h=sc.Head("right","contrast").fit(r);cal=subset(r,r["task"]!="right")
        self.assertTrue(np.isnan(h.predict(r,cal)).all())
    def test_relative_bad_reference_abstains(self):
        r=rows();h=sc.Head("right","relative").fit(r);self.assertTrue(np.isnan(h.predict(r)).all())
    def test_scoring_cognition_does_not_conflate_feet(self):
        r=rows();q,y=sc.eligibility(r,"motor");self.assertTrue((y[r["task"]=="feet"]==1).all())
        z=rows(domain="zhou");q,_=sc.eligibility(z,"motor");self.assertFalse(q.any())
    def test_partition_and_hard_cue_gate(self):
        self.assertFalse(set(b.HELD)&set(b.FIT))
        for dom,pp in b.FIT.items():self.assertFalse(set(pp)&(set(b.TUNE[dom])|set(b.CHECK[dom])))
        h={k:{"passes_controls":True} for k in sc.HEADS}
        reports={d:{"heads":h} for d in ("bnci","scherer")}
        v=b.historical_gate(reports,reports)
        self.assertTrue(v["evidence_pass"]);self.assertFalse(v["risk_allowed"])

if __name__=="__main__":unittest.main()
