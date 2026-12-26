import unittest
import numpy as np
from neuroai import cognitive_evidence as c, cognitive_evidence_data as d
from neuroai import typed_ocular_benchmark as old
from neuroai.cognitive_evidence_benchmark import partitions
from neuroai.cognitive_evidence_supplement import veto

class CognitiveEvidenceTests(unittest.TestCase):
    def fake(self):
        rng=np.random.default_rng(65);rs=[]
        for p in (1,2):
            for task in ("mi","ssvep","p300"):
                y=np.repeat([0,1,2],12) if task=="mi" else np.zeros(36,int)
                x=rng.normal(size=(36,c.D))
                x[:,1]+=(y==1)*2;x[:,2]+=(y==2)*2
                if task!="mi":x[:,c.LOW]+=2
                kind=np.where(y>0,"hand","fixation") if task=="mi" else np.full(36,task)
                rs.append(dict(motor=x,local=rng.normal(size=(36,8)),topo=rng.normal(size=(36,60)),
                    y=y,kind=kind,trial=np.repeat(np.arange(9),4),phase=np.tile(np.arange(4),9),person=np.full(36,p),
                    record=np.full(36,f"{task}-{p}"),domain=np.full(36,task),session=np.zeros(36,int),start=np.arange(36.),
                    eog_rms=np.ones(36),valid=np.ones(36,bool)))
        return c.combine(rs)
    def test_partitions_no_overlap(self):
        fit,tune,check,held=partitions()
        ids=[{p for _,p,_ in a} for a in (fit,tune,check,held)]
        self.assertTrue(all(not a&b for i,a in enumerate(ids) for b in ids[i+1:]))
        self.assertEqual(set(t for t,p,s in held),{"mi","ssvep","p300"})
    def test_ssvep_nonoverlap(self):
        x,g,p=d.events_windows([0.,2.7,7.8],[5.,5.,5.],"ssvep",12000,1000)
        self.assertTrue(np.all(np.diff(x)>=1000))
        self.assertEqual(x[:2].tolist(),[0,1000])
    def test_p300_flash_clusters(self):
        x,g,p=d.events_windows([0.,.22,.44,.66,.88,1.1,1.32,5.,5.22,5.44,5.66,5.88],[1.]*12,"p300",10000,1000)
        self.assertTrue(np.all(np.diff(x)>=1000));self.assertEqual(x.tolist(),[0,1000,5000])
        self.assertEqual(g.tolist(),[0,0,1])
    def test_weights_class_and_kind_balanced(self):
        r=self.fake();w=c.weights(r,r["y"]);y=r["y"]
        np.testing.assert_allclose([w[y==i].sum() for i in range(3)],[len(w)/3]*3)
        np.testing.assert_allclose([w[r["kind"]==i].sum() for i in ("fixation","ssvep","p300")],[len(w)/9]*3)
    def test_denominator_excludes_low(self):
        r=self.fake();q=c.matrix(r,"exclude_denominator")
        v={k:a.copy() for k,a in r.items()};v["motor"][:,:c.N]+=10
        q2=c.matrix(v,"exclude_denominator")
        ix=np.arange(12*c.N+c.N,24*c.N)
        np.testing.assert_allclose(q[:,ix],q2[:,ix])
    def test_stable_weights_bounded(self):
        r=self.fake();w,s,m=c.stable_effects(r)
        self.assertEqual(m["record_count"],2)
        self.assertTrue(np.all((w[c.LOW]>=.15)&(w[c.LOW]<=1)))
        self.assertTrue(np.all(w[np.setdiff1d(np.arange(c.D),c.LOW)]==1))
    def test_all_heads_and_exact_attribution(self):
        r=self.fake();st=c.Study().fit(r);s,g=st.score(r);self.assertEqual(set(s),set(c.DIRECT))
        self.assertTrue(np.all(st.heads["suppress"].weight[c.LOW]==0))
        self.assertTrue(np.all(st.heads["attenuate"].weight[c.LOW]==.25))
        self.assertTrue(np.allclose(s["retain"].sum(1),1))
        audit=c.attribution(r,st.heads["retain"],s["retain"]);self.assertLess(audit["max_logit_error"],1e-8)
        self.assertEqual(g.shape,(len(r["y"]),))
        q=c.all_policies(s,g);self.assertEqual(len(q),len(c.DIRECT)+len(c.MODES)*len(c.THRESHOLDS))
    def test_policy_rescue_never_overwrites(self):
        raw=np.array([[.1,.8,.1],[.8,.1,.1],[.8,.1,.1],[np.nan]*3])
        alt=np.tile([.1,.1,.8],(4,1));stable=alt.copy();stable[2]=[.1,.8,.1]
        gate=np.array([.9,.9,.9,.9])
        z=c.policy(raw,alt,stable,gate,.5,"rescue")
        np.testing.assert_array_equal(old.commands(z),[1,2,0,0])
        self.assertTrue(np.isnan(z[3]).all())
        z=c.policy(raw,alt,stable,np.array([.1,.9,.9,np.nan]),.5,"hybrid")
        np.testing.assert_array_equal(old.commands(z),[0,2,0,0])
    def test_risk_rejects_new_error_and_correct_loss(self):
        r=self.fake();n=len(r["y"]);raw=np.tile([.8,.1,.1],(n,1));a=raw.copy();k=np.flatnonzero(r["y"]==0)[0];a[k]=[.1,.8,.1]
        self.assertFalse(c.compare(r,raw,a)["pass_risk"])
        i=np.flatnonzero(r["y"]==1)[0];raw[i]=[.1,.8,.1];a=raw.copy();a[i]=[.8,.1,.1]
        self.assertFalse(c.compare(r,raw,a)["pass_risk"])
    def test_freeze_confirmation_failure(self):
        r=self.fake();raw=np.tile([.8,.1,.1],(len(r["y"]),1));good=raw.copy();good[r["y"]==1]=[.1,.8,.1]
        bad=raw.copy();bad[r["y"]==0]=[.1,.8,.1]
        chosen,h=c.freeze(r,{"retain":raw,"rescue":good},r,{"retain":raw,"rescue":bad})
        self.assertEqual(h["proposed"],"rescue");self.assertEqual(chosen,"retain")
    def test_dual_veto_never_creates_or_flips(self):
        raw=np.array([[.1,.8,.1],[.1,.1,.8],[.8,.1,.1],[np.nan]*3])
        negative=np.array([[.9,.05,.05],[.9,.05,.05],[.9,.05,.05],[.9,.05,.05]])
        gate=np.array([.1,.8,.1,.1])
        z=veto(raw,negative,gate,.7)
        np.testing.assert_array_equal(old.commands(z),[0,2,0,0])
        self.assertTrue(np.isnan(z[3]).all())
    def test_non_dilution_changes_prior_without_new_inputs(self):
        r=self.fake();a=c.Head("cognitive_retain",np.ones(c.D)).fit(r)
        b=c.Head("cognitive_retain",np.ones(c.D)).fit(r,negative_multiplier=2.)
        self.assertFalse(np.allclose(a.clf.intercept_,b.clf.intercept_))
        self.assertEqual(a.clf.coef_.shape,b.clf.coef_.shape)
    def test_no_commands_attribution(self):
        r=self.fake();st=c.Study().fit(r);s=np.tile([.8,.1,.1],(len(r["y"]),1))
        a=c.attribution(r,st.heads["retain"],s)
        self.assertEqual(a["max_logit_error"],0)
        self.assertEqual(sum(v["false"]["n"] for v in a["tasks"].values()),0)

if __name__=="__main__":unittest.main()
