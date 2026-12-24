import unittest
import numpy as np
from neuroai import paired_onset as o,paired_onset_data as d,paired_onset_benchmark as b
from neuroai import module_synchrony as s

def row(n=100):
    rng=np.random.default_rng(51)
    return dict(power=np.exp(rng.normal(1,.3,(n,12,15))),ok=np.ones(n,bool),tick=np.arange(n),
        y=np.zeros(n,int),trial=np.arange(n)//20,phase=np.zeros(n,int),person="test",domain="phys-paired",date=0,run=1)

def command(w,ok=None):
    n=len(w)
    return dict(motion=np.array([.85,.85,.72,.72])[:n],direction=np.array([.44,.19,.18,.19])[:n],witness=np.asarray(w,float),tick=np.arange(n),ok=np.ones(n,bool) if ok is None else np.asarray(ok,bool))

class PairedOnset(unittest.TestCase):
    def test_two_rest_states_required_by_caller(self):
        a,b=row(),row()
        b["ok"][:80]=False
        self.assertIsNone(o.baseline([a,b]))
    def test_robust_baseline_positive(self):
        base=o.baseline([row(),row()])
        self.assertEqual(base["center"].shape,(2,2,15))
        self.assertTrue((base["scale"]>=.25).all())
    def test_complete_disjoint_windows(self):
        r=row(240)
        a=o.interval(r,0,20);b=o.interval(r,20,30)
        self.assertEqual(a["tick"][-1]+4,b["tick"][0])
        self.assertFalse(set(a["tick"])&set(b["tick"]))
    def test_no_future_features(self):
        r=row();base=o.baseline([row(),row()])
        a=o.witness_features(r,base)
        rr={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in r.items()}
        rr["power"][50:]*=100
        np.testing.assert_allclose(o.witness_features(rr,base)[:50],a[:50],equal_nan=True)
    def test_no_label_or_cue_features(self):
        r=row();base=o.baseline([row(),row()])
        x=o.witness_features(r,base)
        r.update(y=np.full(100,2),phase=np.ones(100),trial=np.arange(100))
        np.testing.assert_allclose(x,o.witness_features(r,base),equal_nan=True)
    def test_lookback_and_invalid_reset(self):
        r=row();r["ok"][10]=False;r["tick"][30:]+=1
        x=o.witness_features(r,o.baseline([row(),row()]))
        self.assertTrue(np.isnan(x[:4]).all());self.assertTrue(np.isnan(x[10:15]).all())
        self.assertTrue(np.isnan(x[30:34]).all());self.assertTrue(np.isfinite(x[34]).all())
    def test_missing_reference_abstains(self):
        self.assertTrue(np.isnan(o.witness_features(row(),None)).all())
    def test_rest_plan(self):
        starts,y,t,ph=d.plan(9760,[(0,60.2,"T0")],1)
        self.assertEqual(len(starts),237)
        self.assertTrue((y==0).all())
    def test_bilateral_label_mapping(self):
        ev=[(0,4,"T0"),(4,4,"T1"),(8,4,"T2")]
        _,a,_,_=d.plan(1920,ev,6)
        self.assertEqual(set(a),{0,3,4})
        _,b,_,_=d.plan(1920,ev,4)
        self.assertEqual(set(b),{0,1,2})
    def test_no_async_recovery_without_persistent_witness(self):
        for w in [[.1,.9,.9,.1],[.9,.1,.9,.9],[.9,np.nan,.9,.9]]:
            r=command(w)
            if w[1]==.9:continue
            self.assertFalse(o.gated(r,(.8,.8,1),.8).any())
        self.assertEqual(o.gated(command([.1,.9,.9,.1]),(.8,.8,1),.8).tolist(),[0,0,1,0])
    def test_gate_cannot_create_command(self):
        r=command([.9,.9,.9,.9])
        z=o.gated(r,(.8,.8,1),.8)
        possible=s.synchronize(r,.8,.8,1)
        self.assertTrue(np.all((z==0)|(z==possible)))
    def test_synchronous_unchanged(self):
        r=dict(motion=np.array([.9,.9,.9]),direction=np.array([.9,.9,.9]),ok=np.ones(3,bool),tick=np.arange(3),witness=np.array([.1,.1,np.nan]))
        self.assertEqual(o.gated(r,(.8,.8,2),.8).tolist(),[0,2,2])
        self.assertFalse(o.gated(r,(.8,.8,2),.8,True).any())
    def test_quality_gap_blocks_recovery(self):
        r=command([.9,.9,.9,.9],ok=[1,1,0,1])
        self.assertFalse(o.gated(r,(.8,.8,2),.8).any())
        r=command([.9,.9,.9,.9]);r["tick"][2:]+=2
        self.assertFalse(o.gated(r,(.8,.8,2),.8).any())
    def test_gate_prefix_invariant(self):
        r=command([.9,.9,.9,.9]);z=o.gated(r,(.8,.8,2),.8)
        for n in range(1,len(z)+1):
            np.testing.assert_array_equal(z[:n],o.gated({k:v[:n] for k,v in r.items()},(.8,.8,2),.8))
    def test_policy_abstains_if_no_selection(self):
        self.assertFalse(o.gated(command([.9,.9,.9,.9]),None,.8).any())
    def test_cohorts_disjoint(self):
        self.assertTrue(set(d.DEV).isdisjoint(d.TEST))
        self.assertTrue(set(b.NEW_REST).isdisjoint(range(101,111)))
    def test_history_split_no_overlap(self):
        r=row()
        cal,hold=b.split_history(r)
        self.assertGreater(hold["tick"][0]-cal["tick"][-1],4)
    def test_rest_count_unique_time(self):
        r=row(4);r.update(motion=np.ones(4),direction=np.ones(4),witness=np.ones(4))
        a=b.rest_counts([r],[np.array([0,1,1,2])])
        self.assertEqual(a["episodes"],2)
        self.assertEqual(a["exposure_minutes"],1/60)

if __name__=="__main__":unittest.main()
