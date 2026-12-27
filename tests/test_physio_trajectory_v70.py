import unittest
import numpy as np
from neuroai import physio_trajectory as p,physio_trajectory_data as d,physio_trajectory_benchmark as b

def rows(seed=70,person=1,domain="scherer"):
    rng=np.random.default_rng(seed);tasks=np.repeat(np.tile(["right","feet","word","subtraction","navigation"],12),4);n=len(tasks)
    r=dict(task=tasks,y=np.where(tasks=="right",2,0),kind=np.where(tasks=="right","hand",tasks),
           trial=np.repeat(np.arange(n//4),4),phase=np.tile(np.arange(4),n//4),
           record=np.full(n,f"{domain}-{person}-{seed}"),person=np.full(n,person),domain=np.full(n,domain),
           session=np.full(n,seed),start=np.repeat(np.arange(n//4)*12,4)+np.tile(np.arange(4),n//4))
    for k in ("current","reference","previous","previous2","post"):r[k]=rng.normal(0,.2,(n,12,5))
    r["current"][tasks=="right",3,1]-=.6;r["current"][tasks=="feet",4,1]-=.8
    r["refdiff"]=abs(rng.normal(.1,.03,(n,12,5)));return r

class FakeRaw:
    def __init__(self,x,names):
        self.x=x;self.ch_names=list(names);self.info={"sfreq":250};self.n_times=x.shape[1]
    def get_data(self,picks):return self.x[[self.ch_names.index(k) for k in picks]]

class PhysioTrajectoryTests(unittest.TestCase):
    def test_features_do_not_use_metadata_or_post(self):
        r=rows()
        for mode in (*p.MODES,"pre"):
            x=p.features(r,mode)
            altered=dict(r,task=np.full(len(r["y"]),"word"),y=np.zeros(len(r["y"])),phase=np.zeros(len(r["y"])),post=r["post"]+100)
            np.testing.assert_allclose(x,p.features(altered,mode))
    def test_mirror_involution(self):
        r=rows();m={**r,**{k:r[k][:,p.MIRROR] for k in ("current","reference","previous","previous2")}}
        np.testing.assert_array_equal(p.MIRROR[p.MIRROR],np.arange(12))
        np.testing.assert_allclose(p.features(r,"trajectory"),p.features(m,"trajectory",mirror=True))
    def test_missing_reference_fails(self):
        r=rows();profile=p.reference_profile(r)
        r["reference"][0]=np.nan
        self.assertFalse(p.reference_valid(r,profile)[0])
        self.assertTrue(np.isfinite(p.features(r,"absolute")[0]).all())
        self.assertFalse(np.isfinite(p.features(r,"trajectory")[0]).all())
    def test_actual_past_and_post_not_a_feature(self):
        rng=np.random.default_rng(70);x=rng.normal(0,10e-6,(9,3000))
        args=([1000,1250],[2,2],["hand","hand"],[0,0],[0,1],1,0,"scherer")
        r=d.extract(FakeRaw(x,d.CENTRAL),*args,anchors=[1000,1000],post=[-1,2000])
        x2=x.copy();x2[:,1500:]*=5
        s=d.extract(FakeRaw(x2,d.CENTRAL),*args,anchors=[1000,1000],post=[-1,2000])
        for mode in p.MODES:np.testing.assert_allclose(p.features(r,mode),p.features(s,mode),equal_nan=True)
        self.assertFalse(np.allclose(r["post"][1],s["post"][1]))
    def test_missing_physical_channel_is_not_imputed(self):
        rng=np.random.default_rng(71);x=rng.normal(0,10e-6,(8,3000))
        r=d.extract(FakeRaw(x,d.CENTRAL[:-1]),[1000],[2],["hand"],[0],[0],1,0,"scherer")
        self.assertTrue(np.isnan(r["current"][0,8]).all());self.assertTrue(np.isnan(r["current"][0,9:]).all())
    def test_separate_effector_and_cognition_labels(self):
        r=rows();q,y=p.eligibility(r,"motor")
        self.assertTrue((y[r["task"]=="feet"]==1).all());self.assertTrue((y[r["task"]=="word"]==0).all())
        _,h=p.eligibility(r,"hand");self.assertTrue((h[r["task"]=="feet"]==0).all())
        _,l=p.eligibility(r,"left");self.assertFalse(l.any())
        ext=dict(r,domain=np.full(len(y),"external"));q,_=p.eligibility(ext,"motor");self.assertFalse(q.any())
    def test_trial_permutation_preserves_groups_and_rest(self):
        r=rows();r["task"][:4]="rest";a=p.permute_trials(r,7001);z=p.permute_trials(r,7001)
        np.testing.assert_array_equal(a["task"],z["task"])
        self.assertTrue((a["task"][:4]=="rest").all());self.assertFalse(np.array_equal(a["task"],r["task"]))
        self.assertEqual(dict(zip(*np.unique(a["task"],return_counts=True))),dict(zip(*np.unique(r["task"],return_counts=True))))
        for k in np.unique(r["trial"]):self.assertEqual(len(np.unique(a["task"][r["trial"]==k])),1)
    def test_phase_control_half(self):
        r=rows();a=r["phase"].astype(float)
        m=p.metric(r,a,a,"right");self.assertEqual(m["auc"],.5);self.assertEqual(m["strata"],4)
        self.assertIsNone(p.metric(r,a,a,"left")["auc"])
    def test_profile_budget_and_selection(self):
        r=rows();h=p.Head("right","absolute").fit(r);w,c=h.profile(r)
        self.assertEqual(c,[[10,10],[10,10]]);self.assertIsNotNone(w)
        q=r["task"]=="right";r["current"][q]=np.nan
        self.assertIsNone(h.profile(r)[0])
    def test_locked_model_rehydration_exact(self):
        r=rows();h=p.Head("right","absolute").fit(r);k=p.Head.restore("right","absolute",h.metadata())
        np.testing.assert_allclose(h.predict(r),k.predict(r),atol=1e-12)
        np.testing.assert_allclose(h.predict(r,r),k.predict(r,r),atol=1e-12)
    def test_weights_by_phase_class(self):
        r=rows();q,y=p.eligibility(r,"right");w=p.balanced(r,q,y)
        for ph in range(4):
            self.assertAlmostEqual(w[(r["phase"]==ph)&(y==0)].sum(),1.)
            self.assertAlmostEqual(w[(r["phase"]==ph)&(y==1)].sum(),1.)
    def test_risk_preserves_base_and_abstains_if_missing(self):
        s={"base_command":np.array([2,0,0,0]),"left_selected":np.array([.99,.99,.99,.1]),"right_selected":np.array([.01,.01,.01,.9]),"feet_selected":np.array([.01,np.nan,.9,.01]),"hand_selected":np.ones(4),"motor_selected":np.array([1,1,1,np.nan])}
        np.testing.assert_array_equal(b.candidate(s,(.55,.45,.50,.05)),[2,0,0,0])
        np.testing.assert_array_equal(b.candidate(s,None),s["base_command"])
    def test_partitions_disjoint(self):
        for dom in b.HELD:
            self.assertFalse(set(b.HELD[dom])&(set(b.FIT.get(dom,()))|set(b.TUNE.get(dom,()))|set(b.CHECK.get(dom,()))))
        for dom in b.FIT:self.assertFalse(set(b.FIT[dom])&(set(b.TUNE.get(dom,()))|set(b.CHECK.get(dom,()))))
if __name__=="__main__":unittest.main()
