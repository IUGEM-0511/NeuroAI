import unittest
import numpy as np
from neuroai import spatial_ocular as so
from neuroai import spatial_ocular_benchmark as b
from neuroai.spatial_gaze_v58 import trajectory,excursion,optical_qc
from neuroai import physio_ocular as po

NAMES=("Fp1","Fz",*so.MOTOR,"Pz")
FS=250
class TestSpatialCorrection(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(58);t=np.arange(FS)/FS
        self.e=(30*np.sin(2*np.pi*2*t)[None,None,:]+r.normal(0,2,(48,1,FS)))
        transfer=np.linspace(1,.2,len(NAMES))
        self.x=transfer[None,:,None]*self.e+3*np.sin(2*np.pi*10*t)[None,None,:]+r.normal(0,1,(48,len(NAMES),FS))
        self.model=so.SpatialOcular(NAMES,FS).fit(self.x[:24],self.e[:24],self.x[24:40],self.e[24:40],self.e[:24]*.1)
    def test_prior_and_contrast_geometry(self):
        q=so.topology(NAMES);self.assertGreater(q[NAMES.index("Fp1")],q[NAMES.index("C3")])
        l=so.laplacian(NAMES);np.testing.assert_allclose(l.sum(1),0);self.assertEqual(l.shape,(2,len(NAMES)))
        with self.assertRaises(ValueError):so.laplacian(("C3","C4","Cz"))
    def test_independent_reliability_and_caps(self):
        self.assertGreater(self.model.validation_n,0)
        self.assertTrue(np.all((self.model.reliability>=0)&(self.model.reliability<=1)))
        a,q,v=self.model.apply(self.x[40:],self.e[40:]);self.assertTrue(q.all())
        d=self.x[40:]-a["spatial"]
        self.assertGreater(np.linalg.norm(d),0)
        self.assertGreater(np.mean(v["anterior_gain"]),np.mean(v["central_gain"]))
        for lo,hi,cap in ((8,13,.1),(13,30,.075)):
            self.assertTrue((po.band_delta(self.x[40:],d,FS,lo,hi,True)<=cap+1e-8).all())
            x=np.einsum("lc,nct->nlt",self.model.lap,self.x[40:]);z=np.einsum("lc,nct->nlt",self.model.lap,d)
            self.assertTrue((po.band_delta(x,z,FS,lo,hi,False)<=cap+1e-8).all())
        self.assertTrue((v["energy"]<=.25+1e-8).all())
    def test_invalid_or_missing_calibration_falls_back(self):
        x=self.x[40:].copy();e=self.e[40:].copy();e[0,0,0]=np.nan
        a,q,v=self.model.apply(x,e);self.assertFalse(q[0]);np.testing.assert_equal(a["spatial"][0],x[0]);self.assertTrue(np.isnan(v["mu"][0]))
        m=so.SpatialOcular(NAMES,FS);a,q,v=m.apply(x,self.e[40:]);self.assertFalse(q.any());np.testing.assert_equal(a["spatial"],x)
    def test_spatial_contrast_common_reference_invariance(self):
        x=self.x[40:];common=np.linspace(-3,3,FS)[None,None,:]
        np.testing.assert_allclose(so.local_log_power(x,NAMES,FS),so.local_log_power(x+common,NAMES,FS),atol=1e-10)
    def test_missing_neighbors_rejected(self):
        with self.assertRaises(ValueError):so.SpatialOcular(("C3","Cz","C4"),FS)

class TestIndependentProtocol(unittest.TestCase):
    def test_route_invalid_eog_always_raw(self):
        r={"stats":{"load":np.array([0.,.9,np.nan])},"valid":np.array([True,True,False]),"lap":{k:np.full((3,2,2),i) for i,k in enumerate(so.ARMS)}}
        s={k:np.full((3,3),i) for i,k in enumerate(so.ARMS)}
        x,l=b.route(r,s,("fixed","spatial"))
        np.testing.assert_equal(x[:,0],[1,4,0]);np.testing.assert_equal(l[:,0,0],[1,4,0])
    def test_classwise_risk_gate_no_compensation(self):
        a=dict(eligible=[10,10],correct=[3,4],wrong=[1,1],false_windows={"eo":[1,1],"ocular":[0,0]})
        self.assertTrue(b.not_worse(a,dict(a,correct=[4,4])))
        self.assertFalse(b.not_worse(a,dict(a,correct=[5,3])))
        self.assertFalse(b.not_worse(a,dict(a,correct=[4,4],false_windows={"eo":[0,2],"ocular":[0,0]})))
        self.assertFalse(b.not_worse(a,dict(a,correct=[4,4],wrong=[0,2])))
        self.assertFalse(b.not_worse(a,a))
    def test_optical_interpolation_no_extrapolation_or_long_gap(self):
        t=np.arange(101)/100;a=np.stack((100*t,10*t),1)
        z=trajectory(a,t,np.linspace(.1,.9,101));self.assertIsNotNone(z);self.assertAlmostEqual(excursion(z),np.hypot(80,8))
        self.assertIsNone(trajectory(a,t,np.linspace(-.1,.9,101)))
        a[30:40]=np.nan;self.assertIsNone(trajectory(a,t,np.linspace(.1,.9,101)))
    def test_optical_invalid_values_are_not_movements(self):
        a=np.array([[1,2,3,4,5,6],[32768,2,3,4,5,6],[1,2,3,4,5,6]],float)
        p=np.array([[1,1],[1,1],[1,0]],float)
        z=optical_qc(a,p)
        self.assertTrue(np.isnan(z[1,:2]).all());self.assertTrue(np.isnan(z[2,2:4]).all())
        np.testing.assert_equal(z[:,4:],a[:,4:])
        self.assertTrue(np.isfinite(z[0]).all())
    def test_cue_label_trial_and_negative_count(self):
        y=np.array([1]*4+[2]*4+[0,0]);r=dict(y=y,trial=np.r_[[1]*4,[2]*4,3,4],kind=np.array(["hand"]*8+["ocular","eo"]))
        s=np.array([[.1,.8,.1]]*4+[[.1,.1,.8]]*4+[[.1,.8,.1],[.8,.1,.1]])
        z=b.metrics(r,s);self.assertEqual(z["eligible"],[1,1]);self.assertEqual(z["correct"],[1,1]);self.assertEqual(z["false_windows"]["ocular"],[1,0])

if __name__=="__main__":unittest.main()
