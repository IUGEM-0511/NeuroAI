import tempfile,unittest
from pathlib import Path
import numpy as np
from neuroai import delayed_intent_data as d
from neuroai import delayed_intent as m
from neuroai.delayed_experiment_plan import plan

class DataTests(unittest.TestCase):
    def test_participant_splits_disjoint(self):
        groups={k:{(dom,p) for dom,ps in v.items() for p in ps} for k,v in d.SPLIT.items()}
        self.assertFalse(groups["fit"]&groups["validation"])
        self.assertFalse(groups["fit"]&groups["audit"])
        self.assertFalse(groups["validation"]&groups["audit"])
        self.assertEqual(len(list(d.records())),178)
        self.assertEqual(len(list(d.records(include_excluded=True))),180)
    def test_graz_late_never_touches_arrow_or_offset(self):
        fs=250;ev=[(1000,1),(3000,2),(5100,3)]
        s,y,p,t,tick=d.window_plan(ev,"graz",fs,7000)
        for i,(a,c) in enumerate(ev):
            q=(t==i*3+1)&(p==d.LATE)
            self.assertTrue(q.any());self.assertTrue((s[q]>=a+375).all());self.assertTrue((s[q]+250<=a+1000).all())
            e=(t==i*3+1)&(p==d.EARLY)
            self.assertTrue((s[e]+250<=a+round(1.25*fs)).all())
    def test_zhou_idle_is_not_motor(self):
        e=[(1000,5),(5500,2)];s,y,p,t,k=d.window_plan(e,"zhou",500,9000)
        self.assertTrue((y[t==1]==5).all());self.assertTrue((s[(t==1)&(p==d.LATE)]+500<=3500).all())
    def test_fixation_and_blank_do_not_overlap_cues(self):
        fs=250;a=1000;b=3100
        iv=d.intervals([(a,1),(b,2)],"graz",fs,5000)
        for lo,hi,y,p,t in iv:
            if y==0:self.assertGreaterEqual(lo,a+4*fs);self.assertLess(hi,b-2*fs)
            if y==6:self.assertTrue(hi<=a or (lo>=a+4*fs and hi<=b))
    def test_invalid_event_count_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"e.tsv";p.write_text("onset\tduration\ttrial_type\tvalue\tsample\n1\t4\tleft_hand\t2\t250\n")
            with self.assertRaises(ValueError):d.parse_events(p,"graz",250,2000)
    def test_correct_name_not_numeric_event_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"e.tsv"
            types=["feet","left_hand","right_hand","tongue"]*12
            p.write_text("onset\tduration\ttrial_type\tvalue\tsample\n"+"\n".join(f"{i*8}\t4\t{c}\t99\t{i*8*250}" for i,c in enumerate(types)))
            e=d.parse_events(p,"graz",250,48*8*250)
            self.assertEqual([v[1] for v in e[:4]],[3,1,2,4])
    def test_trailing_features_no_future(self):
        rng=np.random.default_rng(46);x=rng.normal(size=(22,1000))*5
        s=np.array([0,63]);a,q=d.extract(x,250,s)
        xx=x.copy();xx[:,313:]+=1000;b,_=d.extract(xx,250,s)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(a.shape,(2,24,5));self.assertTrue(q.all())
    def test_artifact_rejected(self):
        x=np.random.default_rng(46).normal(size=(22,1000))*5;x[0,100]=5000
        _,q=d.extract(x,250,np.array([0,250]));self.assertEqual(q.tolist(),[False,True])

class ModelTests(unittest.TestCase):
    def test_nonoverlap_confirmation(self):
        z=m.stable(np.ones(7,int)*2,np.arange(7),True)
        np.testing.assert_array_equal(z,[0,0,0,0,2,2,2])
    def test_independent_confirmation_breaks_on_gaps_or_wrong_side(self):
        z=m.stable(np.array([2,2,2,2,2,1,2,2,2,2]),np.array([0,1,2,4,5,6,7,8,9,10]),True)
        self.assertFalse(z.any())
    def test_profile_only_nonmotor(self):
        x=np.random.default_rng(46).normal(size=(80,24,5));y=np.r_[np.zeros(40,int),np.ones(40,int)]
        p=m.personal_profile(x,y,np.ones(80,bool));x[40:]+=1e6;p2=m.personal_profile(x,y,np.ones(80,bool))
        np.testing.assert_array_equal(p[0],p2[0]);np.testing.assert_array_equal(p[1],p2[1])
    def test_features_shapes_and_no_phase_input(self):
        x=np.zeros((5,24,5));self.assertEqual(m.controls(x).shape,(5,32))
        self.assertEqual(m.physiology(x).shape,(5,39));self.assertEqual(m.direction_features(x).shape,(5,18))
    def fixture(self):
        n=12
        return dict(person="p",domain="graz",run=0,y=np.repeat([1,2,5],4),phase=np.ones(n,int),
            trial=np.repeat(np.arange(3),4),tick=np.arange(n),ok=np.ones(n,bool),
            motion=np.ones(n)*.95,direction=np.ones(n)*.95,witness=np.ones(n)*.95,
            side=np.ones(n)*.95,left=np.ones(n)*.01,right=np.ones(n)*.95)
    def test_recovery_never_overwrites_base_direction(self):
        r=self.fixture();base=np.zeros(12,int);base[5]=1
        z=m.protected(r,base,.6,.7,.8)
        self.assertTrue(np.all((base==0)|(z==0)|(base==z)));self.assertEqual(z[4],2);self.assertEqual(z[5],0)
    def test_invalid_window_resets_sustained(self):
        r=self.fixture();r["ok"][3]=False
        z=m.protected(r,np.zeros(12,int),.6,.7,.8)
        self.assertEqual(z[3],0);self.assertEqual(z[4],0);self.assertEqual(z[8],2)
    def test_risk_durations_and_class_specific_pairing(self):
        a=self.fixture();b=dict(a,domain="zhou")
        audit=m.RiskAudit([a,b]);z=np.zeros(12,int);z2=z.copy();z2[8]=2
        x=audit.metric([z2,z]);y=audit.metric([z,z2])
        self.assertFalse(m.compare(x,y)["no_increase"])
        self.assertAlmostEqual(x["graz"]["5"]["hours"],4*.25/3600)
        self.assertFalse(m.passes(y))
    def test_frozen_validation_abstains_if_risk_violated(self):
        a=self.fixture();a["tick"]=np.array([0,1,2,3,10,11,12,13,20,21,22,23])
        f=m.calibrate([a])
        for v in f.values():self.assertTrue(m.passes(v["metrics"]))
        self.assertTrue(m.compare(f["baseline"]["metrics"],f["delayed"]["metrics"])["no_increase"])

class ProposedPlanTests(unittest.TestCase):
    def test_randomized_matched_cue_plan_balanced_and_reproducible(self):
        a=plan(4,46);self.assertEqual(a,plan(4,46));self.assertNotEqual(a,plan(4,47))
        for b in range(4):
            z=[r for r in a["trials"] if r["block"]==b]
            self.assertEqual({(r["cue"],r["instruction"]) for r in z},{(s,i) for s in ("left","right") for i in ("imagine","attend_only")})
            self.assertEqual({r["directional_arrow_seconds"] for r in z},{1.25})
            self.assertEqual({r["post_arrow_task_seconds"] for r in z},{3.0})
        self.assertIn("not conducted",a["status"])

if __name__=="__main__":unittest.main()
