import unittest
import numpy as np
from neuroai import state_drift as d, cognitive_safety as s, state_trajectory as t
from neuroai.paired_onset import interval

def row(state="eo",seed=54,n=160):
    rng=np.random.default_rng(seed)
    v=rng.normal(0,.12,(n,8))
    v[:,0]+=3 if state=="ec" else -3
    v[:,1]+=6 if state==s.UNKNOWN else -3
    return dict(person="fixture",domain="fixture",date=1,run=0,posterior=v,p_ok=np.ones(n,bool),
                power=np.exp(rng.normal(1,.25,(n,12,15))),ok=np.ones(n,bool),tick=np.arange(n),
                y=np.zeros(n,int),phase=np.ones(n,int),trial=np.arange(n)//20)

class Drift(unittest.TestCase):
    def setUp(self):
        self.ref={k:[row(k,54)] for k in d.STATES};self.cal={k:[row(k,55)] for k in d.STATES}
        self.router=d.DriftRouter(self.ref,self.cal)
    def test_hist_calibration_and_probability(self):
        self.assertTrue(self.router.available)
        for k in d.STATES:
            a=self.router.probabilities(row(k,56));np.testing.assert_allclose(a.sum(1),1)
            self.assertGreater(np.mean(a.argmax(1)==d.STATES.index(k)),.95)
        self.assertTrue(all(v in d.TEMPS for v in self.router.temps))
    def test_missing_negative_or_calibration_fails_closed(self):
        ref=dict(self.ref);del ref[s.UNKNOWN]
        self.assertFalse(d.DriftRouter(ref,self.cal).available)
        cal=dict(self.cal);cal["ec"]=[row("ec",n=20)]
        model=d.DriftRouter(self.ref,cal)
        self.assertFalse(model.available);self.assertTrue((model.decisions(row())==s.UNKNOWN).all())
    def test_current_and_future_do_not_change_past(self):
        r=row();a=self.router.decisions(r)
        r["posterior"][80:]=1e3;r["p_ok"][80:]=False
        np.testing.assert_array_equal(a[:81],self.router.decisions(r)[:81])
    def test_no_label_or_motor_dependence(self):
        r=row();a=self.router.decisions(r);r["power"]*=1e8;r["y"][:]=2;r["ok"][:]=False
        np.testing.assert_array_equal(a,self.router.decisions(r))
    def test_history_gap_artifact(self):
        r=row();a=self.router.decisions(r)
        self.assertTrue((a[:12]==s.UNKNOWN).all());self.assertTrue((a[12:]=="eo").any())
        r["tick"][60:]+=3
        self.assertTrue((self.router.decisions(r)[60:72]==s.UNKNOWN).all())
        r=row();r["p_ok"][40]=False
        self.assertTrue((self.router.decisions(r)[41:53]==s.UNKNOWN).all())
    def test_novelty_and_drift(self):
        r=row();r["posterior"][:,2:]+=3
        c,drift,ready=self.router.inspect(r)
        self.assertTrue((c==s.UNKNOWN).all());self.assertTrue(drift.any());self.assertTrue(ready.any())
    def test_ocular_reject(self):
        self.assertTrue((self.router.decisions(row(s.UNKNOWN))==s.UNKNOWN).all())
    def test_no_posterior(self):
        r=row();del r["posterior"];del r["p_ok"]
        self.assertTrue((self.router.decisions(r)==s.UNKNOWN).all())
    def test_temperature_and_metrics(self):
        with self.assertRaises(ValueError):d.temperature([0.,1.],[1,1])
        z=d.probability_metrics([[.9,.05,.05],[.1,.8,.1],[np.nan]*3],[0,1,2])
        self.assertEqual(z["n"],2);self.assertEqual(z["accuracy"],1.);self.assertAlmostEqual(z["ece"],.15)
    def test_disjoint_reference_windows(self):
        r=row(n=280);a=interval(r,1,21);b=interval(r,21,41)
        self.assertLessEqual(a["tick"][-1]*.25+1,b["tick"][0]*.25)
    def test_recovery_prefix_and_no_policy(self):
        r=row(n=22);parent=np.array([0]+[1]*9+[0]+[2]*11)
        pooled=np.tile([.98,.01],(22,1));pooled[10:]=[.01,.98]
        st=np.full(22,"eo",dtype="U20");st[5]=s.UNKNOWN
        base=s.veto_only(r,parent,pooled,pooled,st)
        candidate=d.recover(r,parent,base,pooled,pooled,np.full(22,"eo"),.60)
        self.assertTrue(np.all((candidate==0)|(candidate==parent)))
        self.assertTrue(np.all((base==0)|(candidate==base)))
        np.testing.assert_array_equal(d.recover(r,parent,base,pooled,pooled,st,None),base)
        self.assertGreater((candidate>0).sum(),(base>0).sum())
    def test_historical_risk_gate_rejects_added_nonmovement_commands(self):
        from neuroai import delayed_intent as old
        r=row(n=80);r["y"][20:40]=1
        audit=old.RiskAudit([r]);base=np.zeros(80,int);gain=base.copy();gain[22:30]=1
        self.assertTrue(d.net_gain(audit.metric([base]),audit.metric([gain])))
        gain[42:47]=2
        self.assertFalse(d.net_gain(audit.metric([base]),audit.metric([gain])))
if __name__=="__main__":unittest.main()
