import unittest,tempfile
from pathlib import Path
import numpy as np
from neuroai import continuous_intent as c
from neuroai import continuous_rest_data as d
from neuroai import continuous_rest_benchmark as b
from neuroai import continuous_soft as soft
from neuroai import continuous_soft_benchmark as sb
from neuroai import cross_day as cd

def fixture(n=40):
    x=np.broadcast_to(np.eye(9),(n,2,4,9,9)).copy()
    x[:,0,1,4,4]*=1.2
    return dict(c=x,ok=np.ones(n,bool),end=np.arange(n)*.5+3,y=np.zeros(n,int),trial=np.full(n,-1,int),person="p",kind="rest",domain="dummy")
class Source:
    def score(self,z):
        n=len(z["y"]);return np.tile([.8,.8,.8],(n,1))
def edf(path,tag="EDF+C",unit="uV",seconds=1,truncate=False):
    # Two records; channel order reversed, annotation has a different sample count.
    labels=list(reversed(cd.CHANNELS))+["EDF Annotations"];n=len(labels);nr=2;ns=[4]*9+[2]
    def pad(v,w):return str(v).encode("ascii").ljust(w,b" ")
    h=b"".join(pad(a,w) for a,w in [(0,8),("patient",80),("recording",80),("01.01.01",8),("00.00.00",8),(256*(n+1),8),(tag,44),(nr,8),(seconds,8),(n,4)])
    fields=[(labels,16),([""]*n,80),([unit]*9+[""],8),([-10]*n,8),([10]*n,8),([-100]*n,8),([100]*n,8),([""]*n,80),(ns,8),([""]*n,32)]
    h+=b"".join(b"".join(pad(v,w) for v in vals) for vals,w in fields)
    vals=np.concatenate([np.r_[np.repeat(np.arange(9)+i,4),[0,0]] for i in range(nr)]).astype("<i2").tobytes()
    path.write_bytes(h+(vals[:-1] if truncate else vals))

class ContinuousTests(unittest.TestCase):
    def test_edf_channel_order_and_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.edf";edf(p)
            x=d.read_edf_microvolts(p,4,2)
            self.assertEqual(x.shape,(9,8));np.testing.assert_allclose(x[0],[.8]*4+[.9]*4)
    def test_edf_bad_discontinuous(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.edf";edf(p,tag="EDF+D")
            with self.assertRaises(ValueError):d.read_edf_microvolts(p,4,2)
    def test_edf_bad_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.edf";edf(p,unit="A")
            with self.assertRaises(ValueError):d.read_edf_microvolts(p,4,2)
    def test_edf_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.edf";edf(p,truncate=True)
            with self.assertRaises(ValueError):d.read_edf_microvolts(p,4,2)
    def test_edf_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"x.edf";edf(p)
            with self.assertRaises(ValueError):d.read_edf_microvolts(p,4,8)
    def test_windows_geometry(self):
        x=np.random.default_rng(41).normal(size=(9,1000));z,ok,t=d.general_windows(x,250)
        self.assertEqual(z.shape,(3,2,4,9,9));np.testing.assert_allclose(t,[3,3.5,4]);self.assertTrue(ok.all())
    def test_windows_local_future_invariance(self):
        x=np.random.default_rng(41).normal(size=(9,2000));a,q,t=d.general_windows(x,250)
        x[:,1000:]*=12;u,v,_=d.general_windows(x,250)
        np.testing.assert_array_equal(a[t<=4],u[t<=4]);np.testing.assert_array_equal(q[t<=4],v[t<=4])
    def test_windows_quality(self):
        x=np.random.default_rng(41).normal(size=(9,1000));x[0,:375]=0
        _,ok,_=d.general_windows(x,250);self.assertFalse(ok[0])
    def test_event_excludes_mixed_windows(self):
        t=np.arange(3,9,.5);y,j=d.assign_events(t,[dict(trial_type="mi",onset=2,duration=4)],{"mi":3})
        np.testing.assert_array_equal(t[y==3],[5,5.5,6]);self.assertEqual((j>=0).sum(),3)
    def test_event_overlap_rejected(self):
        with self.assertRaises(ValueError):d.assign_events(np.arange(3,9,.5),[dict(trial_type="mi",onset=0,duration=6),dict(trial_type="mi",onset=1,duration=6)],{"mi":3})
    def test_persistence_causal(self):
        np.testing.assert_array_equal(c.persist([1,1,1,-1,1,1,2,2],2),[-1,1,1,-1,-1,1,-1,2])
    def test_persistence_bad_quality_reset(self):
        np.testing.assert_array_equal(c.persist([3,3,-1,3,3],3),[-1,-1,-1,-1,-1])
    def test_no_backfill(self):
        a=c.persist([1],2);b=c.persist([1,1],2)
        self.assertEqual(a[0],b[0]);self.assertEqual(b[1],1)
    def test_episode_starts(self):
        np.testing.assert_array_equal(c.episode_starts([-1,1,1,-1,2,2,1]),[False,True,False,False,True,False,True])
    def test_invalid_evidence(self):
        with self.assertRaises(ValueError):c.persist([0,1],2)
    def test_every_guard_subset(self):
        base=np.array([1,1,1,2,-1,2,2,2]);a=np.array([1,1,0,1,1,1,0,1],bool);n=~a
        for p in c.guard(base,a,n).values():self.assertTrue(((p==-1)|(p==base)).all())
    def test_profile_no_positive_labels(self):
        q=fixture();r=fixture();q["y"][0]=1
        with self.assertRaises(ValueError):c.RestProfile(Source(),{"open":q},{"open":r},np.broadcast_to(np.eye(9),(4,9,9)),True)
    def test_profile_requires_both_states(self):
        q=fixture();r=fixture();r["ok"][:]=False
        p=c.RestProfile(Source(),{"open":q,"closed":q},{"open":q,"closed":r},np.broadcast_to(np.eye(9),(4,9,9)),True)
        self.assertFalse(p.ready)
        a,b,_=p.score(q,Source().score(q));self.assertFalse(a.any());self.assertFalse(b.any())
    def test_profile_fit_cal_minimum(self):
        self.assertIsNone(c.cloud(np.ones((14,32)),np.ones((16,32)),np.full(16,.8)))
    def test_profile_threshold_never_lower(self):
        cl=c.cloud(np.ones((15,32)),np.ones((16,32)),np.full(16,.2))
        self.assertEqual(cl.threshold,.7);self.assertGreaterEqual(cl.radius,.25)
    def test_profile_typical_novelty(self):
        q=fixture();ref=np.broadcast_to(np.eye(9),(4,9,9))
        p=c.RestProfile(Source(),{"closed":q},{"closed":q},ref,True)
        self.assertTrue(p.ready);_,nov,ratio=p.score(q,Source().score(q))
        self.assertFalse(nov.any());self.assertTrue(np.isfinite(ratio).all())
    def test_features_shape(self):
        q=fixture();self.assertEqual(c.features(q["c"],np.broadcast_to(np.eye(9),(4,9,9))).shape,(40,32))
    def test_reference_bad_quality(self):
        q=fixture();q["ok"][:]=False;ref,ok=c.reference([q])
        self.assertFalse(ok);self.assertTrue(np.isfinite(ref).all())
    def test_chronological_profile_disjoint(self):
        q=fixture(355)
        a=b.section(q,0,60,True);z=b.section(q,60,120,True);h=b.section(q,120,180)
        self.assertEqual(len(a["end"]),20);self.assertEqual(len(z["end"]),20);self.assertEqual(len(h["end"]),115)
        self.assertEqual(a["end"][-1],60);self.assertEqual(z["end"][0],63);self.assertEqual(h["end"][0],123)
    def test_rest_reference_failure_abstains(self):
        q=fixture();r=c.commands(Source(),q,np.broadcast_to(np.eye(9),(4,9,9)),False)
        self.assertTrue((r["motion"]["shared"]==-1).all());self.assertTrue((r["hand"]["shared"]==-1).all())
    def test_missing_personal_profile_abstains(self):
        q=fixture();r=c.commands(Source(),q,np.broadcast_to(np.eye(9),(4,9,9)),True)
        self.assertTrue((r["hand"]["shared"]>0).all());self.assertTrue((r["hand"]["score"]==-1).all())
    def test_rest_risk_participant_units(self):
        row=dict(person="p",kind="rest",windows=20,seconds=10,quality_rejected=0,profile_valid=True,hand={k:dict(false_frames=0,episodes=0,left=0,right=0) for k in c.METHODS})
        a=b.aggregate_rest([row,row],"hand")
        self.assertEqual(a["people"],1);self.assertEqual(a["windows"],40);self.assertAlmostEqual(a["methods"]["shared"]["upper95_people_any_false"],.95)
    def test_soft_requires_previous_evidence(self):
        base=np.array([-1,1,1]);scores=np.array([[.6,.4,.5],[.8,.2,.8],[.8,.2,.8]])
        np.testing.assert_array_equal(soft.soft(base,scores,np.ones(3,bool),"hand"),[-1,1,1])
    def test_soft_direction_conflict(self):
        np.testing.assert_array_equal(soft.soft(np.array([-1,1]),np.array([[.7,.9,.8],[.8,.2,.8]]),np.ones(2,bool),"hand"),[-1,-1])
    def test_soft_cannot_use_bad_prior(self):
        sc=np.array([[.6,.4,.8],[.8,.2,.8]])
        np.testing.assert_array_equal(soft.soft(np.array([-1,1]),sc,np.array([False,True]),"hand"),[-1,-1])
    def test_soft_no_new_frames(self):
        base=np.array([-1,1,2,-1,2]);sc=np.array([[.8,.2,.8],[.8,.2,.8],[.8,.8,.8],[.8,.8,.8],[.8,.8,.8]])
        for v in soft.compare(base,sc,np.ones(5,bool),np.ones(5,bool),np.ones(5,bool),"hand").values():
            self.assertTrue(((v==base)|(v==-1)).all())
    def test_soft_motion_lower_threshold(self):
        np.testing.assert_array_equal(soft.soft(np.array([-1,3]),np.array([[.55,.5,.5],[.8,.5,.5]]),np.ones(2,bool),"motion"),[-1,3])
    def test_exploratory_not_promoted(self):
        self.assertFalse(sb.POLICY["release"]);self.assertTrue(sb.POLICY["exploratory"])
    def test_no_promotion(self):
        self.assertFalse(b.POLICY["promotion"])

if __name__=="__main__":unittest.main()
