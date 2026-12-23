import unittest
import numpy as np
from neuroai import physio_evidence as ph
from neuroai import physio_evidence_data as d
from neuroai import physio_focal_data as f
from neuroai import physio_evidence_benchmark as b
from neuroai import physio_focal_benchmark as fb
from neuroai import personal_cognition as pc
from neuroai import personal_cognition_data as old

def synthetic_row(x,y,domain="net",person="sub-1",day="01",task="01",ok=None):
    n=len(x)
    return dict(domain=domain,person=person,session=day,task=task,x=x,y=np.asarray(y),ok=np.ones(n,bool) if ok is None else np.asarray(ok,bool),end=2+np.arange(n)*.5,trial=np.arange(n),on=np.zeros(n))

class PhysioTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(44);self.width=4*(2*len(d.CHANNELS)+2*len(d.PAIRS))
        self.x=self.rng.normal(0,.4,(80,self.width));self.y=np.repeat([0,3],40)
        self.r=synthetic_row(self.x,self.y)
        self.p=ph.RhythmProfile.fit("net",[self.r])
    def test_region_shape(self):self.assertEqual(ph.region_power(self.x,"net").shape,(80,4,4))
    def test_region_invalid_width(self):
        with self.assertRaises(ValueError):ph.region_power(self.x[:,:-1],"net")
    def test_physical_shin(self):
        for k in sum(ph.REGIONS["shin_a"],()):self.assertIn(k,old.SHIN)
        self.assertNotIn("C3",old.SHIN)
    def test_region_db_conversion(self):
        x=np.zeros((1,self.width));x[0,:60]=np.log(10.)
        np.testing.assert_allclose(ph.region_power(x,"net"),10.)
    def test_focal_replaces_only_central(self):
        aug=np.c_[self.x,np.ones((80,8))]
        a=ph.region_power(aug,"net");z=ph.region_power(self.x,"net")
        np.testing.assert_allclose(a[:,:,:2],ph.DB)
        np.testing.assert_allclose(a[:,:,2:],z[:,:,2:])
    def test_reference_causal(self):
        p=np.arange(80*16,dtype=float).reshape(80,4,4);ok=np.ones(80,bool);end=self.r["end"]
        a=ph.causal_reference(p,ok,end);p[45:]+=1000
        z=ph.causal_reference(p,ok,end)
        np.testing.assert_allclose(a[:45],z[:45],equal_nan=True)
    def test_reference_no_current(self):
        p=np.zeros((80,4,4));p[40]=100
        a=ph.causal_reference(p,np.ones(80,bool),self.r["end"])
        self.assertTrue((a[40]==0).all());self.assertTrue(np.isnan(a[0]).all())
    def test_reference_invalid_axis(self):
        with self.assertRaises(ValueError):ph.causal_reference(np.zeros((3,4,4)),np.ones(3,bool),[1,2,2])
    def test_reference_missing_support(self):
        a=ph.causal_reference(np.zeros((80,4,4)),np.zeros(80,bool),self.r["end"]);self.assertTrue(np.isnan(a).all())
    def test_profile_inference_shape(self):
        a=self.p.extract(self.x,self.r["ok"],self.r["end"])
        self.assertEqual(a["feat"].shape,(80,45));self.assertEqual(a["direction"].shape,(80,9));self.assertEqual(a["control"].shape,(80,24));self.assertTrue(a["ok"].all())
    def test_missing_baseline(self):
        with self.assertRaises(ValueError):ph.RhythmProfile.fit("net",[synthetic_row(self.x,np.full(80,3))])
    def test_reference_no_inference_labels(self):
        a=ph.extract(self.p,self.r);v=dict(self.r,y=np.zeros(80,int),trial=np.zeros(80,int),on=np.ones(80)*100)
        z=ph.extract(self.p,v)
        for k in ("feat","direction","evidence","right","left"):np.testing.assert_array_equal(a[k],z[k])
    def test_contralateral_right_gate(self):
        x=np.zeros((80,self.width));p=ph.RhythmProfile.fit("net",[synthetic_row(x,self.y)])
        for band in (1,2,3):
            for c in ph.REGIONS["net"][0]:x[40:,band*len(d.CHANNELS)+d.CHANNELS.index(c)]=-1
        a=p.extract(x,self.r["ok"],self.r["end"])
        self.assertTrue(a["right"][40:].all());self.assertFalse(a["left"][40:].any());self.assertTrue((a["evidence"][40:]>=0).all())
    def test_global_attenuation_not_specific(self):
        x=np.zeros((80,self.width));p=ph.RhythmProfile.fit("net",[synthetic_row(x,self.y)])
        x[40:,:60]=-1
        a=p.extract(x,self.r["ok"],self.r["end"]);self.assertTrue((a["evidence"][40:]<0).all())
    def test_refresh_uses_only_rest(self):
        v=self.x.copy();v[:40,:60]+=1
        r=synthetic_row(v,self.y);q,diag=self.p.refresh([r])
        v[40:]+=999
        z,_=self.p.refresh([synthetic_row(v,self.y)])
        self.assertTrue(diag["updated"]);np.testing.assert_allclose(q.centers,z.centers)
    def test_refresh_no_mutation(self):
        before=self.p.centers.copy();v=self.x.copy();v[:40,:60]+=2
        self.p.refresh([synthetic_row(v,self.y)]);np.testing.assert_array_equal(before,self.p.centers)
    def test_small_drift_keeps_profile(self):
        p,diag=self.p.refresh([self.r]);self.assertIs(p,self.p);self.assertFalse(diag["updated"])
    def test_low_usable_reference(self):
        p,diag=self.p.refresh([synthetic_row(self.x,np.r_[np.zeros(8,int),np.full(72,3)])]);self.assertIs(p,self.p);self.assertFalse(diag["available"])
    def test_no_future_perturbation(self):
        a=self.p.extract(self.x,self.r["ok"],self.r["end"]);v=self.x.copy();v[50:]+=100
        z=self.p.extract(v,self.r["ok"],self.r["end"]);np.testing.assert_allclose(a["feat"][:50],z["feat"][:50])
    def test_spatial_common_mode_removal(self):
        x=np.tile(np.arange(500.),(len(d.CHANNELS),1));np.testing.assert_allclose(f.spatial_contrast(x,d.CHANNELS,"net"),0)
    def test_focal_requires_real_neighbor(self):
        with self.assertRaises(ValueError):f.spatial_contrast(np.ones((len(d.CHANNELS)-1,500)),d.CHANNELS[1:],"net")
    def test_focal_left_right(self):
        x=np.zeros((len(d.CHANNELS),500));x[d.CHANNELS.index("C3")]=2
        a=f.spatial_contrast(x,d.CHANNELS,"net");np.testing.assert_allclose(a[0],2);np.testing.assert_allclose(a[1],0)
    def test_focal_logpower_and_invalid_windows(self):
        x=self.rng.normal(size=(2,750));a=f.logpower(x,250,np.array([2.,2.5,3.]),np.array([1,0,1],bool));self.assertEqual(a.shape,(3,8));self.assertTrue(np.isnan(a[1]).all());self.assertTrue(np.isfinite(a[[0,2]]).all())
    def test_focal_timeline_bounds(self):
        with self.assertRaises(ValueError):f.logpower(np.zeros((2,500)),250,np.array([2.5]),np.array([True]))
    def test_physical_picks(self):self.assertEqual(d.physical_picks([x.lower() for x in d.CHANNELS]),[x.lower() for x in d.CHANNELS])
    def test_picks_missing(self):
        with self.assertRaises(ValueError):d.physical_picks(d.CHANNELS[:-1])
    def test_picks_duplicate(self):
        with self.assertRaises(ValueError):d.physical_picks(list(d.CHANNELS)+["c3"])
    def test_window_quality(self):
        x=self.rng.normal(size=(15,1500));v=d.window_features(x);self.assertTrue(v["ok"].all());self.assertEqual(v["x"].shape,(9,self.width))
    def test_window_artifact(self):
        x=self.rng.normal(size=(15,1500));x[0,250]=1000
        self.assertFalse(d.window_features(x)["ok"][0])
    def test_rest_markers(self):
        a=[(1.,"S111"),(301.5,"S131"),(602.,"S151"),(301.25,"boundary")]
        self.assertEqual(d.rest_segments(a,226000),[(250,75250),(75375,150375),(150500,225500)])
    def test_rest_boundary_reject(self):
        with self.assertRaises(ValueError):d.rest_segments([(0,"S111"),(300,"S131"),(600,"S151"),(150,"boundary")],225000)
    def test_rest_missing_marker(self):
        with self.assertRaises(ValueError):d.rest_segments([(0,"S111"),(300,"S131")],225000)
    def test_rest_overlap(self):
        with self.assertRaises(ValueError):d.rest_segments([(0,"S111"),(299,"S131"),(600,"S151")],225000)
    def test_net_terminal_clipping(self):
        e=[dict(onset=i*7.,duration=5.,sample=i*1750,trial_type="rest" if i%2 else "right_hand") for i in range(25)]
        e[-1]["duration"]=4.75
        y,_,_=d.net_labels(np.arange(2,173.,.5),e)
        self.assertIn(3,y);self.assertIn(0,y)
    def test_net_wrong_duration(self):
        e=[dict(onset=i*7.,duration=5.,sample=i*1750,trial_type="rest" if i%2 else "right_hand") for i in range(25)]
        e[4]["duration"]=4.75
        with self.assertRaises(ValueError):d.net_labels(np.arange(2,173.,.5),e)
    def test_net_reject_unknown_label(self):
        with self.assertRaises(ValueError):d.net_labels(np.arange(2,10,.5),[dict(trial_type="foo")])
    def test_protect_veto_only(self):
        a=dict(person="p",session="a",task="r",domain="net",end=np.arange(4.),ok=np.ones(4,bool),motion=np.array([.8,.9,.6,.95]),direction=np.array([.9,.9,.1,.1]))
        z=dict(a,motion=np.array([.8,.2,.7,.9]),direction=np.array([.9,.9,.9,.1]))
        v=ph.protect([a],[z])[0]
        np.testing.assert_allclose(v["motion"],[.8,np.nan,.6,.95],equal_nan=True)
        np.testing.assert_allclose(v["direction"],[.9,np.nan,np.nan,.1],equal_nan=True)
    def test_protect_identity(self):
        a=dict(person="p",session="a",task="r",domain="net",end=np.arange(4.))
        with self.assertRaises(ValueError):ph.protect([a],[dict(a,person="q")])
    def test_protect_direction_missing(self):
        a=dict(person="p",session="a",task="r",domain="net",end=np.arange(4.),ok=np.ones(4,bool),motion=np.ones(4),direction=np.ones(4))
        with self.assertRaises(ValueError):ph.protect([a],[dict(a,direction=None)])
    def test_protect_cannot_create_active_frames(self):
        a=dict(person="p",session="a",task="r",domain="net",end=np.arange(5.)*.5,ok=np.ones(5,bool),motion=np.array([.9,.3,.9,.9,.9]),direction=None)
        z=dict(a,motion=np.array([.9,.9,.2,.9,.9]))
        v=ph.protect([a],[z])[0]
        x,_=pc.decisions(a["motion"],None,a["ok"],a["end"],.8,1.01);y,_=pc.decisions(v["motion"],None,v["ok"],v["end"],.8,1.01)
        self.assertTrue(np.all(~y|x))
    def test_net_group_split(self):
        rows=[]
        for i in range(1,20):
            for day in d.DAYS:
                for run in d.RUNS:rows.append(synthetic_row(self.x,self.y,person=f"sub-{i}",day=day,task=run))
        p=b.people_for("net",rows)
        self.assertEqual(p["sub-14"][-1][0]["session"],"02");self.assertEqual(p["sub-15"][-1][0]["session"],"04")
        self.assertEqual(p["sub-15"][2][0]["task"],"01");self.assertEqual(p["sub-15"][-1][0]["task"],"02")
    def test_no_release(self):self.assertFalse(b.POLICY["release"]);self.assertFalse(fb.POLICY["release"])

if __name__=="__main__":unittest.main()
