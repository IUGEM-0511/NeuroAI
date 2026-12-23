import unittest
import numpy as np
from neuroai import effector_rhythm as m,effector_rhythm_data as d,wrcc_rhythm_data as w
from neuroai import delayed_intent_data as old
from neuroai import effector_rhythm_benchmark as b

def rows(n=90,person="wrcc-1",domain="wrcc",date=0,run=0):
    return dict(person=person,domain=domain,date=date,run=run,power=np.ones((n,12,14)),
        y=np.arange(n)%3+1,phase=np.full(n,old.LATE),trial=np.arange(n),tick=np.arange(n),ok=np.ones(n,bool))

class Rhythms(unittest.TestCase):
    def test_grid_exact_mean(self):
        a=np.broadcast_to(np.arange(12)[None,:,None]+1,(2,12,15))
        np.testing.assert_array_equal(m.band_power(a,((8,12),))[:,0,0],[2.5,2.5])
    def test_grid_rejects_bad_edge(self):
        with self.assertRaises(ValueError):m.band_power(np.ones((2,12,15)),((7,12),))
    def test_four_broad_controls(self):
        x=np.ones((3,12,15))
        self.assertEqual(m.features(x,x,"power").shape,(3,60))
        self.assertEqual(m.features(x,x,"topology").shape,(3,60))
        self.assertEqual(m.features(x,x,"adaptive").shape,(3,90))
    def test_wrcc_montage_without_imputation(self):
        self.assertEqual(len(w.CHANNELS),14)
        self.assertNotIn("CPz",w.CHANNELS)
        x=np.ones((3,12,14))
        self.assertEqual(m.features(x,x,"power").shape,(3,56))
        np.testing.assert_equal(m.features(x,x,"adaptive"),np.zeros((3,90)))
    def test_extract_fine_rhythm_and_bad_window(self):
        fs=1000;t=np.arange(fs*2)/fs
        x=np.array([20*np.sin(2*np.pi*10*t+i) for i in range(14)])
        x[:,fs:]=0
        a,ok=d.extract(x,fs,[0,fs],w.CHANNELS)
        self.assertEqual(a.shape,(2,12,14));self.assertEqual(ok.tolist(),[True,False])
        self.assertTrue(np.isnan(a[1]).all())
        self.assertEqual(d.BANDS[int(np.argmax(a[0].mean(1)))],(10,12))
    def test_extract_bounds(self):
        with self.assertRaises(ValueError):d.extract(np.zeros((15,500)),500,[1])
    def test_mix_ref_strict(self):
        a=np.ones((12,15));self.assertIsNone(m.mix_ref(a,None))
        np.testing.assert_equal(m.mix_ref(a,a*3),a*2)
        self.assertAlmostEqual(m.shift(a,a*2),np.log(2))
    def test_ref_quality(self):
        r=rows(60);r["ok"][:13]=False
        self.assertIsNone(m.ref([r]))
    def test_wrcc_split(self):
        r=rows();a,h,multi,hold=m.split([r],"wrcc")
        self.assertEqual(set(a[0]["trial"]),set(range(45)))
        self.assertEqual(set(h[0]["trial"]),set(range(45,60)))
        self.assertFalse(multi or hold)
        _,e=b.final_blocks([r]);self.assertEqual(set(e[0]["trial"]),set(range(60,90)))
    def test_wang_split(self):
        r=rows(240,domain="wang")
        a,h,_,_=m.split([r],"wang")
        self.assertEqual(len(a[0]["trial"]),160);self.assertEqual(len(h[0]["trial"]),80)
        p,e=b.final_blocks([r]);self.assertEqual(len(p[0]["trial"]),40);self.assertEqual(len(e[0]["trial"]),200)
        self.assertTrue(set(p[0]["trial"]).isdisjoint(e[0]["trial"]))
    def test_donor_does_not_need_unused_dates(self):
        self.assertTrue(all(r[3] in (d.first(r[2]),d.last(r[2])) for r in d.records("fit")))
    def test_zhou_dates_disjoint(self):
        r=[rows(60,domain="zhou",date=j,run=k) for j,n in ((0,3),(3,2),(4,2)) for k in range(n)]
        a,h,ml,mh=m.split(r,"zhou")
        self.assertEqual([(z["date"],z["run"]) for z in a],[(0,0),(0,1)])
        self.assertEqual([(z["date"],z["run"]) for z in ml],[(0,0),(0,1),(3,0)])
        self.assertEqual([(z["date"],z["run"]) for z in mh],[(3,1),(4,0),(4,1)])
        self.assertEqual(h[0]["run"],2)
    def test_left_recovery_never_relabels(self):
        r=rows(6);r.update({k:np.ones(6)*.99 for k,_,_ in m.HEADS})
        r.update(direction=np.zeros(6),right=np.zeros(6),foot=np.zeros(6))
        base=np.array([0,0,2,0,1,0])
        pred=b.left_only(r,base,(.6,.6))
        self.assertEqual(pred.tolist(),[0,1,2,1,1,1])
        np.testing.assert_equal(b.left_only(r,base,None),base)
    def test_left_recovery_preserves_quality(self):
        r=rows(5);r.update({k:np.ones(5) for k,_,_ in m.HEADS});r.update(direction=np.zeros(5),right=np.zeros(5),foot=np.zeros(5))
        r["ok"][2]=False;r["tick"][-1]=7
        self.assertEqual(b.left_only(r,np.zeros(5,int),(.6,.6)).tolist(),[0,1,0,0,0])
    def test_multiday_unavailable_abstains(self):
        r=rows();s,_=m.score([r],{},{});self.assertTrue(np.isnan(s["aligned_multi"][0]["motion"]).all())
    def test_column_label_free_prediction(self):
        r=rows(90);r["power"]+=np.random.default_rng(3).random(r["power"].shape);a={r["person"]:m.ref([r])}
        model=m.HeadModel([r],a,"adaptive");s=model.score(r["power"][:2],a[r["person"]])
        self.assertEqual(set(s),{k for k,_,_ in m.HEADS})
        for x in s.values():self.assertEqual(x.shape,(2,));self.assertTrue(((x>=0)&(x<=1)).all())
    def test_partial_extreme_risk_day(self):
        r=rows(3);r["y"][:]=3
        a=b.Audit([r]);z=[np.zeros(3,int)];bad=[np.array([0,2,0])]
        self.assertFalse(a.strict(bad,a.metric(z),a.risks(z),a.dayrisk(z)))
    def test_missing_stage_policy_abstains(self):
        r=rows(6);s={k:[r] for k in m.METHODS}
        np.testing.assert_equal(b.select_person(s,{},"multi")[0],np.zeros(6,int))

if __name__=="__main__":unittest.main()
