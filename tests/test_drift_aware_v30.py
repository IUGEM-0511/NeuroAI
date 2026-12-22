import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from neuroai import cross_day as cd
from neuroai import drift_aware as da
from neuroai import openbmi_scale_data as data
from neuroai import openbmi_scale_benchmark as bench

def record(p,y,b,right,hard,distance=.5,ok=None,available=True):
    y=np.array(y);b=np.array(b);a=np.column_stack([1-np.asarray(right),np.zeros(len(y)),right])
    z=dict(heads=a,hard=np.array(hard),uniform=np.array(hard))
    return dict(person=p,y=y,base=b,adapted={.5:z,1.:z},drift=None if distance is None else dict(distance=distance),ok=np.ones(len(y),bool) if ok is None else np.asarray(ok),adaptation_available=available)

class DriftV30Tests(unittest.TestCase):
    def test_complete_people_split(self):
        self.assertEqual(len(data.DONOR+data.DEV+data.AUDIT+data.TEST),54)
        self.assertEqual(len(set(data.DONOR+data.DEV+data.AUDIT+data.TEST)),54)
        self.assertEqual(len(data.AUDIT),36);self.assertEqual(len(data.TEST),6);self.assertEqual(len(data.JOBS),104)
    def test_reference_identity(self):
        r=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N))
        a=dict(ref=r,ref_ok=True,prefix_rms=2.,prefix_good=40)
        self.assertAlmostEqual(da.drift(a,a)["distance"],0.)
        self.assertEqual(da.drift(a,a)["amplitude_log_ratio"],0)
    def test_known_log_shift(self):
        r=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N))
        a=dict(ref=r,ref_ok=True,prefix_rms=2.,prefix_good=40)
        b=dict(ref=r*2,ref_ok=True,prefix_rms=4.,prefix_good=40)
        self.assertAlmostEqual(da.drift(a,b)["distance"],2*np.log(2))
    def test_invalid_reference_no_route(self):
        r=record(1,[2],[-1],[.99],[.99],distance=None)
        np.testing.assert_array_equal(da.candidate(r,(1.,"all",(.5,.5,0)),.5),[-1])
    def test_interpolation_endpoints_and_midpoint(self):
        a=np.broadcast_to(np.eye(cd.N),(len(cd.BANDS),cd.N,cd.N))
        b=4*a
        np.testing.assert_allclose(da.interpolate(a,b,0),a)
        np.testing.assert_allclose(da.interpolate(a,b,1),b)
        np.testing.assert_allclose(da.interpolate(a,b,.5),2*a)
    def test_routing_fixed_cutoff(self):
        r=record(1,[2],[-1],[.9],[.9],distance=.5)
        self.assertTrue(da.route(r,"low",.5));self.assertFalse(da.route(r,"high",.5))
        self.assertFalse(da.route(r,"high",None))
    def test_never_overwrite_left_or_invalid(self):
        r=record(1,[1,2,0],[1,-1,-1],[.99,.99,.99],[.99,.99,.99],ok=[True,True,False])
        np.testing.assert_array_equal(da.candidate(r,(1.,"all",(.5,.5,0)),.5),[1,2,-1])
    def test_route_unavailable_preserves_base(self):
        r=record(1,[2,2],[2,-1],[.99,.99],[.99,.99],available=False)
        np.testing.assert_array_equal(da.candidate(r,(.5,"all",(.5,.5,0)),.5),[2,-1])
    def test_strict_new_error_even_when_net_zero(self):
        r=record(1,[0,0,1,2],[2,-1,-1,-1],[.1,.99,.1,.99],[.1,.99,.1,.99])
        p=da.candidate(r,(1.,"all",(.5,.5,.5)),.5)
        d=da.paired([r],[p]);self.assertEqual(d["0"]["added"],1);self.assertEqual(d["0"]["removed"],1)
        self.assertFalse(da.strict_gain(d))
    def test_selection_no_negative_addition(self):
        r=record(1,[0,1,2],[-1,-1,-1],[.1,.1,.99],[.1,.1,.99])
        f=da.select([r]);self.assertIsNotNone(f["policy"]);self.assertEqual(f["development"]["2"]["added"],1)
    def test_audit_36_zero_errors_pass(self):
        vv=[record(i,[0,1,2],[-1,-1,-1],[.1,.1,.99],[.1,.1,.99]) for i in range(36)]
        f=da.select(vv[:2]);r=da.audit(vv,f)
        self.assertTrue(r["statistical"]);self.assertLessEqual(r["bounds"]["0"]["upper"],.10)
    def test_audit_missing_person_fails(self):
        r=record(1,[0,1,2],[-1,-1,-1],[.1,.1,.99],[.1,.1,.99])
        self.assertFalse(da.audit([r],da.select([r]))["statistical"])
    def test_duplicate_person_not_independent(self):
        r=record(1,[0,1,2],[-1,-1,-1],[.1,.1,.99],[.1,.1,.99])
        with self.assertRaises(ValueError):da.paired([r,r],[r["base"],r["base"]])
    def test_failures_partition(self):
        y=np.array([2]*6);ok=np.array([1,0,1,1,1,1],bool)
        s=np.array([[.1,.1,.9],[1,0,0],[.1,.8,.3],[.9,.2,.3],[.2,.6,.5],[.2,.4,.6]])
        p=cd.predict(s);p[~ok]=-1
        flags=np.zeros((6,3),bool);flags[1,1:]=True
        f=da.classify_failures(y,ok,s,p,flags)
        self.assertEqual(sum(f["categories"].values()),6);self.assertTrue(all(v==1 for v in f["categories"].values()))
        self.assertEqual(f["quality_flags"],dict(nonfinite=0,amplitude=1,flat=1))
    def test_ranking_auc_perfect_and_missing(self):
        y=np.array([2,2,1,1]);ok=np.ones(4,bool);s=np.array([[0,.1,.9],[0,.1,.8],[0,.9,.1],[0,.8,.1]])
        self.assertEqual(da.ranking_auc(y,ok,s,1),1.)
        self.assertIsNone(da.ranking_auc(y,ok,s,0))
    def test_fixed_curve_retains_rejected(self):
        r=record(1,[2,2,1],[-1,-1,-1],[.65,.99,.65],[.9,.9,.9],ok=[True,False,True]);r["base_scores"]=r["adapted"][1.]["heads"]
        curve=da.threshold_curve([r]);self.assertEqual(curve[0]["counts"]["right"]["right"],1);self.assertEqual(curve[0]["counts"]["right"]["total"],2);self.assertEqual(curve[2]["counts"]["right"]["right"],0)
    def test_bootstrap_at_person_level(self):
        d=da.bootstrap_delta([.1,.1,.1]);self.assertAlmostEqual(d["mean"],.1);self.assertEqual(d["people"],3)
    def test_corr_missing_and_constant(self):
        self.assertIsNone(da.corr([1,1,1],[1,2,3])["rho"])
        self.assertAlmostEqual(da.corr([1,2,None,3],[2,4,7,6])["rho"],1)
    def test_quality_flags_match(self):
        x=np.ones((cd.N,4500));x[:,:1500]=np.random.default_rng(3).normal(size=(cd.N,1500))*10;x[0,1500:3000]=np.arange(1500)
        flags,_=data.inspect_windows(x,[0,1500,3000]);_,good=cd.windows(x,[0,1500,3000])
        np.testing.assert_array_equal(~flags.any(1),good)
        self.assertTrue(flags[1,1]);self.assertTrue(flags[2,2])
    def test_empty_valid_features_safe(self):
        d={"ok":np.array([False]),"c":np.zeros((1,2,len(cd.BANDS),cd.N,cd.N))}
        self.assertEqual(bench.feats(d,None).shape,(0,bench.FEATURES))
    def test_source_hash_mismatch_fails(self):
        with self.assertRaises(ValueError):data.verify([dict(url="x",bytes=1,sha256="a")],{"x":(1,"b")})
    def test_cache_missing_is_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):data.load_cache(Path(d),1,1)
    def test_person_missing_calibration_class(self):
        self.assertFalse(bench.supported((np.zeros((2,bench.FEATURES)),np.array([1,2]))))

if __name__=="__main__":unittest.main()
