import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroai import cue_decoupling_data as d
from neuroai import cue_decoupling as m

class CueDataTests(unittest.TestCase):
    def test_split_disjoint(self):
        groups={k:{(dom,p) for dom,ps in v.items() for p in ps} for k,v in d.SPLIT.items()}
        self.assertFalse(groups["fit"]&groups["validation"])
        self.assertFalse(groups["fit"]&groups["audit"])
        self.assertFalse(groups["validation"]&groups["audit"])
        self.assertFalse(any(("kaya",9) in x for x in groups.values()))
    def test_same_cue_is_never_same_intent_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"events.tsv"
            p.write_text("onset\tduration\ttrial_type\tvalue\tsample\n1\t1\tleft_hand\t1\t200\n3\t1\tright_hand\t4\t600\n")
            e=d.parse_events(p,"HaLT",200,1000)
            p.write_text(p.read_text().replace("left_hand","cue_left_hand").replace("right_hand","cue_right_hand"))
            n=d.parse_events(p,"NoMT",200,1000)
            self.assertEqual([r[-1] for r in e],[r[-1] for r in n])
            self.assertEqual([r[2] for r in n],[4,5])
            with self.assertRaises(ValueError):d.parse_events(p,"HaLT",200,1000)
    def test_sit_excludes_movement_permitted_rest_and_online(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"events.tsv"
            lines=["onset\tduration\tsample\tvalue"]
            for i in range(181):
                t=i*15
                for s,n,c in ((t,4,201),(t+4,2,202),(t+6,1,203),(t+7,4,1 if i%2 else 2),(t+11,4,200)):
                    lines.append(f"{s}\t{n}\t{s*250}\t{c}")
            p.write_text("\n".join(lines))
            e=d.parse_events(p,"sitstand",250,181*15*250)
            self.assertEqual(len(e),540)
            self.assertEqual({a[2] for a in e},{8,9,10,11})
    def test_complete_windows_only_and_continuous_passive(self):
        s=np.arange(0,1000,20);e=s+160
        y,k,t=d.label_windows(s,e,[(100,200,4,1),(600,200,5,2)],"NoMT",200)
        self.assertTrue(np.all(s[y==4]>=100));self.assertTrue(np.all(e[y==4]<=300))
        self.assertTrue(np.all(s[y==5]>=600));self.assertTrue(np.all(e[y==5]<=800))
        self.assertTrue(np.all(y[(s>=100)&(e<=800)]>=0))
        self.assertFalse(np.any(y==1))
    def test_causal_window_and_artifact(self):
        rng=np.random.default_rng(45);x=rng.normal(size=(9,600))*8
        s,e,z,ok=d.extract(x,200)
        q=x.copy();q[:,200:]+=1000
        _,_,zz,_=d.extract(q,200)
        np.testing.assert_array_equal(z[e<=200],zz[e<=200])
        self.assertEqual(z.shape,(23,11,4))
        q[:,50]=5000;_,_,_,valid=d.extract(q,200)
        self.assertFalse(valid[0])
    def test_profile_requires_negative_reference(self):
        x=np.zeros((60,11,4));ok=np.ones(60,bool)
        self.assertIsNone(m.profile(x,ok,np.ones(60,int)))
        self.assertIsNotNone(m.profile(x,ok,np.zeros(60,int)))

class CueSafetyTests(unittest.TestCase):
    def fixture(self):
        return dict(person="a",task="HaLT",y=np.array([1,1,2,2,4,4,5,5]),cue=np.array([1,1,2,2,1,1,2,2]),
            trial=np.repeat(np.arange(4),2),tick=np.array([1,2,11,12,21,22,31,32]),ok=np.ones(8,bool),
            motion=np.full(8,.9),direction=np.array([.1,.1,.9,.9,.9,.9,.9,.9]),
            witness=np.array([.9,.9,.9,.9,.1,.1,.9,.9]),side=np.array([.1,.1,.9,.9,.9,.9,.9,.9]),
            right=np.array([.1,.1,.95,.95,.95,.95,.2,.2]),left=np.array([.95,.95,.1,.1,.1,.1,.1,.1]))
    def test_persistence_gap_and_conflicting_side(self):
        np.testing.assert_array_equal(m.persist(np.array([2,2,2,1,1,0]),np.array([1,2,4,5,6,7])),[0,2,0,0,1,0])
    def test_veto_is_subset(self):
        r=self.fixture();b=m.baseline_commands(r,.8,.8);p=m.protected_commands(r,b,.5)
        self.assertTrue(np.all((p==0)|(p==b)))
    def test_recovery_is_right_only_no_overwrite(self):
        r=self.fixture();b=np.zeros(8,int);b[1]=1;b[5]=1
        z=m.protected_commands(r,b,.8,.9,.8)
        self.assertEqual(z[1],1);self.assertEqual(z[3],2);self.assertEqual(z[5],0);self.assertEqual(z[7],0)
        self.assertFalse(np.any((b!=0)&(z!=0)&(b!=z)))
    def test_invalid_window_fails_closed(self):
        r=self.fixture();r["ok"][3]=False
        b=m.baseline_commands(r,.8,.8);z=m.protected_commands(r,b,.5,.8,.8)
        self.assertEqual(z[3],0)
    def test_classwise_risk_cannot_be_offset(self):
        r=self.fixture();a=m.Audit([r])
        p=a.metric([np.array([0,1,0,2,0,2,0,0])]);q=a.metric([np.array([0,1,0,2,0,0,0,2])])
        self.assertFalse(m.compare(p,q)["no_increase"])
        self.assertFalse(m.passes(q))
    def test_wrong_direction_disqualifies_trial(self):
        r=self.fixture();a=m.Audit([r]);v=a.metric([np.array([1,2,0,2,0,0,0,0])])
        self.assertEqual(v["1"]["correct"],0);self.assertEqual(v["1"]["wrong_any"],1)
    def test_veto_recovery_calibration_abstains_if_needed(self):
        r=self.fixture();f=m.calibrate([r])
        for a in f.values():self.assertTrue(m.passes(a["metrics"]))
        self.assertTrue(m.compare(f["baseline"]["metrics"],f["recovery"]["metrics"])["no_increase"])
    def test_weights_balanced_across_people_and_states(self):
        y=np.array([0,0,0,0,1,1]);g=np.array(["a","a","a","b","a","b"])
        w=m.weights(y,g);self.assertAlmostEqual(w[y==0].sum(),w[y==1].sum())
        self.assertAlmostEqual(w[(y==0)&(g=="a")].sum(),w[(y==0)&(g=="b")].sum())
    def test_physiology_shapes(self):
        x=np.zeros((4,11,4))
        self.assertEqual(m.controls(x).shape,(4,27));self.assertEqual(m.physiology(x).shape,(4,27))
        self.assertEqual(m.side_features(x).shape,(4,18))

if __name__=="__main__":unittest.main()
