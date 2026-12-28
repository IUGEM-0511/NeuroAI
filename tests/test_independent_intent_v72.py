import unittest
import numpy as np
from neuroai import independent_intent as ii, independent_intent_data as dd
from neuroai.independent_intent_benchmark import split

def fixture():
    n=72;rng=np.random.default_rng(72)
    record=np.repeat(["a","b"],36);trial=np.tile(np.repeat(np.arange(12),3),2);phase=np.tile([0,1,2],24)
    y=trial%2;p=rng.normal(size=(n,7,5));p[:,:3]+=y[:,None,None]*1.5
    ref=rng.normal(size=p.shape)
    return dd.make_rows(p,ref,ref.copy(),y,np.where(y==1,"hand","rest"),trial,phase,1,0,record,trial/12,"sit",np.repeat([0,3],36))

class TestIndependentIntent(unittest.TestCase):
    def test_central_common_mode(self):
        z=np.zeros((2,3,5));z[1]+=2
        x=ii.central(z)
        np.testing.assert_array_equal(x[1,:5],2)
        np.testing.assert_array_equal(x[1,5:],0)
    def test_no_metadata_as_neural_feature(self):
        r=fixture();x=ii.features(r,"hybrid")
        r["slot"][:]=100;r["phase"][:]=99;r["y"][:]=1;r["record"][:]="z"
        np.testing.assert_array_equal(ii.features(r,"hybrid"),x)
    def test_trial_permutation_preserves_strata(self):
        r=fixture();a=ii.permute_trials(r,72001)
        for k in np.unique(r["record"]):
            q=r["record"]==k
            self.assertEqual(a[q].sum(),r["y"][q].sum())
            for t in np.unique(r["trial"][q]):self.assertEqual(len(np.unique(a[q&(r["trial"]==t)])),1)
    def test_no_cross_record_auc(self):
        r=fixture();r["y"]=(r["record"]=="b").astype(int)
        self.assertIsNone(ii.matched_auc(r,r["y"])["auc"])
    def test_common_comparison_mask(self):
        r=fixture();s=r["y"].astype(float);b=s.copy();b[:3]=np.nan
        z=ii.comparable(r,{"a":s,"b":b})
        self.assertEqual(z["a"]["coverage"],z["b"]["coverage"])
    def test_profile_does_not_mutate(self):
        r=fixture();h=ii.Head("central").fit(r);a=h.dump();h.profile(r)
        self.assertEqual(a,h.dump())
    def test_split_whole_run(self):
        cal,test=split(fixture())
        self.assertEqual(set(cal["record"]),{"a"});self.assertEqual(set(test["record"]),{"b"})
    def test_gate_requires_all_controls(self):
        a={"auc":.7,"people":2,"coverage":1};b={"auc":.51,"people":2,"coverage":1}
        self.assertTrue(ii.qualify({"actual":a,"ctl":b},"actual",["ctl"],2))
        self.assertFalse(ii.qualify({"actual":a},"actual",["ctl"],2))
        self.assertFalse(ii.qualify({"actual":a,"ctl":dict(b,auc=.25)},"actual",["ctl"],2))
        self.assertFalse(ii.qualify({"actual":dict(a,coverage=.5),"ctl":b},"actual",["ctl"],2))
    def test_fail_closed(self):
        d=np.array([0,1,2]);s=np.array([.99,.99,np.nan])
        np.testing.assert_array_equal(ii.authorize(d,s,.6,False),[0,0,0])
        np.testing.assert_array_equal(ii.authorize(d,s,None,True),[0,0,0])
        np.testing.assert_array_equal(ii.authorize(d,s,.6,True),[0,1,0])
    def test_offline_clock_skips_online(self):
        e=[]
        t=0
        for posture in range(2):
            for run in range(3):
                for j in range(30):
                    code=1+2*posture+j%2
                    e.extend((t+250*a,1,str(b),"") for a,b in zip([0,4,6,7,11],[201,202,203,code,200]))
                    t+=3750
            e.extend((t+250*a,1,str(b),"") for a,b in zip([0,4,5,6,8],[201,202,203,1,101]));t+=3500
        a=dd.sit_trials(e,250)
        self.assertEqual(len(a),180);self.assertEqual(np.unique(a[:,5]).tolist(),list(range(6)))
    def test_declared_units(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"channels.tsv"
            p.write_text("name\ttype\tunits\nC3\tEEG\tMicrov\n")
            self.assertEqual(dd.declared_microvolts(p),{"C3":"uV"})
            p.write_text("name\ttype\tunits\nC3\tEEG\tunknown\n")
            with self.assertRaises(ValueError):dd.declared_microvolts(p)
    def test_physical_bandpower(self):
        p=np.ones((2,12,7));out=dd.logbands(p)
        self.assertEqual(out.shape,(2,7,5));np.testing.assert_array_equal(out,0)

if __name__=="__main__":unittest.main()
