import unittest
import numpy as np
from neuroai import support_alignment as sa,support_alignment_benchmark as sb,support_alignment_data as sd,coexistence as co,coexistence_data as cd,independent_intent as ii
from test_coexistence_v76 import fixture

class TestSupportAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit=fixture();cls.cal=fixture((4,5),77);cls.held=fixture((9,10,11),78)
        cls.h=sa.RelativeSupport("double","motor",1.).fit(cls.fit)
        cls.g=sa.RelativeSupport("shape","state").fit(cls.fit)
        assert cls.h.calibrate([(cls.cal,cls.cal["y"])])
        assert cls.g.calibrate([(cls.cal,co.labels(cls.cal))])
    def test_disjoint_groups(self):
        self.assertFalse(set(sd.NEW_FORENZO)&set(cd.FIT+cd.CAL+cd.HELD))
        self.assertEqual(len(sd.NEW_SIT),3);self.assertEqual(sd.NEW_BRANDL,(3,4))
    def test_source_defined_incomplete_record(self):
        self.assertEqual(sd.BRANDL_TRIALS.get((4,"news"),72),71);self.assertEqual(sd.BRANDL_TRIALS.get((3,"news"),72),72)
    def test_gain_invariance(self):
        p=self.held["power"];offset=np.arange(7)[None,:,None]*2.
        np.testing.assert_allclose(sa.relative_power({"power":p+offset},"shape"),sa.relative_power({"power":p},"shape"),atol=1e-12)
    def test_double_invariance(self):
        p=self.held["power"];offset=np.arange(7)[None,:,None]+np.arange(5)[None,None,:]*4
        np.testing.assert_allclose(sa.relative_power({"power":p+offset},"double"),sa.relative_power({"power":p},"double"),atol=1e-12)
        self.assertFalse(np.allclose(sa.relative_power({"power":p+offset},"shape"),sa.relative_power({"power":p},"shape")))
    def test_absolute_not_invariant(self):
        p=self.held["power"];self.assertFalse(np.allclose(sa.features({"power":p+10},"absolute","motor"),sa.features({"power":p},"absolute","motor")))
    def test_no_labels_at_inference(self):
        for h in (self.h,self.g):
            a=h.route(self.held);b=h.route({"power":self.held["power"]})
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_missing_channels_fail_closed(self):
        p=self.held["power"].copy();p[0,6,4]=np.nan
        a,prob,d=self.h.route({"power":p});self.assertEqual(a[0],-1);self.assertTrue(np.isnan(prob[0]).all());self.assertTrue(np.isnan(d[0]).all())
        with self.assertRaises(ValueError):self.h.route({"power":p[:,:6]})
    def test_no_calibration_fails_closed(self):
        h=sa.RelativeSupport("shape","motor").fit(self.fit)
        self.assertTrue((h.route(self.held)[0]==-1).all())
        self.assertFalse(h.calibrate([(fixture((4,)),fixture((4,))["y"])]))
        self.assertTrue((h.route(self.held)[0]==-1).all())
    def test_calibration_overlap(self):
        h=sa.RelativeSupport("shape","motor").fit(self.fit)
        with self.assertRaises(ValueError):h.calibrate([(self.fit,self.fit["y"])])
        self.assertIsNone(h.cut)
    def test_three_state_semantics(self):
        with self.assertRaises(ValueError):sa.RelativeSupport("double","state").fit(self.fit,[self.cal])
    def test_budget_and_frozen_params(self):
        r=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==1))
        before=self.h.dump();p,meta=self.h.profile(r,r["y"],10,True)
        self.assertEqual(meta["counts"],[10,10]);self.h.route(r,p);self.assertEqual(before,self.h.dump())
    def test_positive_only_rejects_profile(self):
        r=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==1)&(self.held["y"]==1))
        p,meta=self.h.profile(r,r["y"],10,True);self.assertIsNone(p);self.assertEqual(meta["counts"][0],0)
    def test_positive_probe_not_route(self):
        a=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==1)&(self.held["task"]=="MI"))
        b=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==2)&(self.held["task"]=="MI"))
        probe,c=self.h.positive_probe(a,b,5);self.assertEqual(probe.dtype,bool);self.assertEqual(c,[0,5])
        with self.assertRaises(ValueError):self.h.positive_probe(a,a,5)
    def test_invalid_consumes_budget(self):
        r=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==1))
        r["power"][r["trial"]<10]=np.nan;prof,m=self.h.profile(r,r["y"],10);self.assertIsNone(prof);self.assertEqual(m["counts"],[0,0])
    def test_class_disagreement_prevents_shift(self):
        r=ii.subset(self.held,(self.held["person"]==9)&(self.held["session"]==1))
        r["power"][r["y"]==1,0,1]+=100
        p,m=self.h.profile(r,r["y"],10);self.assertIsNone(p);self.assertIn("disagreement",m["reason"])
    def test_coexistence_penalty_changes_head(self):
        unpenalized=sa.RelativeSupport("double","motor",0.).fit(self.fit)
        self.assertFalse(np.allclose(unpenalized.coef,self.h.coef))
    def test_discordance_not_attribution(self):
        a=np.array([[2,3],[.1,3],[.1,3],[2,3],[np.nan,1]])
        r=np.array([[.1,3],[.1,3],[2,3],[2,3],[.1,3]])
        self.assertEqual(sa.discordance(a,[1,1],r,[1,1]).tolist(),["offset_compatible","both_supported","relative_disagreement","both_unsupported","invalid"])
    def test_transition_no_netting_errors(self):
        m=sb.transitions([1,1,0,0],[0,1,0,1],[1,0,1,0]);self.assertEqual(m["recovered_pos"],1);self.assertEqual(m["lost_pos"],1);self.assertEqual(m["newly_motor_neg"],1);self.assertEqual(m["removed_motor_neg"],1)
    def test_invalid_profile_fails(self):
        with self.assertRaises(ValueError):self.h.route(self.held,dict(shift=np.ones(16)*3))
    def test_cross_person_calibration_invalid(self):
        with self.assertRaises(ValueError):self.h.profile(self.held,self.held["y"],10)

if __name__=="__main__":unittest.main()
