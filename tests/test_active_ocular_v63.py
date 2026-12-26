import unittest
import numpy as np
from neuroai import active_ocular as ac, ocular_correction as oc, counterfactual as cf
from neuroai.ocular_event_data import NAMES
from neuroai.active_ocular_benchmark import Study

class ActiveOcularTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(63);self.fs=250;self.t=np.arange(250)/250
    def record(self,n=48,vertical=False):
        t=self.t;e=self.rng.normal(0,.15,(n,2,250));x=self.rng.normal(0,.5,(n,len(NAMES),250))
        y=np.repeat([3 if vertical else 1,0],n//2)
        for i in range(n//2):
            e[i,i%2]+= (8+i)*np.sin(2*np.pi*(1+i%5)*t)
        x[:,:6]+=oc.predictor(e,250)[:,:1]*.8
        x+=2*np.sin(2*np.pi*10*t)[None,None,:]
        return dict(x=x,e=e,opt=y,group=np.arange(n),trial=np.arange(n),y=np.zeros(n,int),phase=np.zeros(n,int),kind=np.repeat("rest",n))
    def test_greedy_is_permutation_deterministic(self):
        r=self.record();a=ac.active_order(r["e"],250)
        np.testing.assert_array_equal(a,ac.active_order(r["e"],250))
        self.assertEqual(len(np.unique(a)),len(r["e"]))
    def test_empty_selector(self):
        self.assertEqual(len(ac.active_order(np.empty((0,2,250)),250)),0)
    def test_one_per_group(self):
        r=self.record();r["group"]=np.repeat(np.arange(24),2)
        for m in ("active","chronological"):
            q=ac.select(r,4,8,250,m);self.assertEqual(len(q),8);self.assertEqual(len(set(r["group"][q])),8)
            self.assertTrue((r["opt"][q]>0).all())
    def test_unknown_type_not_selected(self):
        r=self.record();r["opt"][:]= -1;self.assertFalse(len(ac.select(r,4,8,250,"active")))
    def test_equal_group_budgets(self):
        f,t,c=[self.record() for _ in range(3)];v=ac.Acquisition(250).fit(f,t,c)
        b=v.meta[4]["matched_budget"]
        self.assertIsNotNone(b)
        for m in ("active","chronological"):self.assertEqual(len(v.selected[4,m]),b)
    def test_deficit_report(self):
        r=self.record(12);v=ac.Acquisition(250).fit(r,r,r);self.assertEqual(v.meta[4]["deficit_to_minimum"],2)
        self.assertIsNone(v.meta[4]["matched_budget"])
        self.assertEqual(v.requests()[4]["missing_groups"],dict(fit=2,tune=2,confirmation=2))
    def test_transfer_validation_fails_missing_control(self):
        r=self.record();r["opt"][:]=1
        self.assertIsNone(ac.transfer_evidence(r,4,ac.transfer_fit(r,ac.reliable_groups(r,4),250),250))
    def test_pair_conditions_and_unique_trials(self):
        r=self.record(32);r["y"]=np.tile([1,2],16);r["phase"]=np.tile([0,0,1,1],8);r["run"]=np.repeat([0,1],16)
        # Each run contains both high and low, different classes and phases.
        r["e"][16:24]*=50;r["e"][8:16]*=.01
        pairs=ac.task_pairs(r,2,250)
        self.assertGreater(len(pairs),0)
        a,b=pairs.T;self.assertTrue((r["y"][a]==r["y"][b]).all());self.assertTrue((r["phase"][a]==r["phase"][b]).all())
        self.assertTrue((r["run"][a]==r["run"][b]).all())
        self.assertEqual(len(np.unique(r["trial"][pairs])),2*len(pairs))
    def test_optical_unknown_never_reference(self):
        r=self.record();r["y"][:]=1;r["opt"][:]=-1
        self.assertEqual(len(ac.task_pairs(r,2,250,True)),0)
    def test_pair_metrics_uses_frozen_low_reference(self):
        f={"raw":np.array([[3.,0.],[0.,0.]]),"good":np.array([[1.,0.],[20.,0.]])}
        m=ac.pair_metrics(f,np.array([[0,1]]));self.assertEqual(m["arms"]["good"]["median"],1);self.assertEqual(m["arms"]["good"]["improved"],1)
    def test_no_protection_with_unknown_tracking(self):
        a,b=self.record(),self.record();a["opt"][:]=-1;b["opt"][:]=-1
        m=ac.StableProtection(NAMES,250).fit_dates(a,b,True)
        self.assertFalse(m.meta["ready"])
        np.testing.assert_array_equal(m.protect(a["x"],a["x"]*.9,a["e"]),a["x"])
    def test_vertical_one_eog_not_authorized(self):
        f,t,c=[self.record(vertical=True) for _ in range(3)]
        for r in (f,t,c):r["e"]=r["e"][:,:1]
        v=ac.VerticalMap(250).fit(f,t,c)
        self.assertFalse(v.meta["ready"])
    def test_route_does_not_change_existing_command(self):
        s=Study(NAMES,250,False);s.template.cutoff=1;s.load_cut=2
        v={"ocular_load":np.array([3.,3.,0.])}
        raw=np.array([[.1,.8,.1],[.8,.1,.1],[.8,.1,.1]])
        cand=np.array([[.1,.1,.8],[.1,.1,.8],[.1,.1,.8]])
        z=s.route(v,{"raw":raw,"active_generic":cand},{"active_generic":np.ones(3,bool)},{"2":"active_generic","1":"raw"})
        np.testing.assert_array_equal(z[0],raw[0]);np.testing.assert_array_equal(z[1],cand[1]);np.testing.assert_array_equal(z[2],raw[2])
if __name__=="__main__":unittest.main()
