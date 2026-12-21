import unittest
import numpy as np
import torch
from neuroai.dual_stage import (activity_features,fit_activity,fit_motor_encoder,motor_features,
    fit_motor_heads,choose_motor_weight,motor_temperature,temperature4,forced_states,
    confirm_candidates,candidate_states,decode_timeline,choose_dual_policy,IDLE_BUDGET,REST_BUDGET)


class DualStageTests(unittest.TestCase):
    def test_activity_features_causal_and_gap(self):
        x=np.arange(5*90,dtype=np.float32).reshape(5,90);ok=np.array([True,True,False,True,True,True])
        a=activity_features(x,ok);b=x.copy();b[4]+=999
        np.testing.assert_allclose(a[:4],activity_features(b,ok)[:4])
        np.testing.assert_allclose(a[2,-90:],0)
        np.testing.assert_allclose(a[1,-180:-90],(x[0]+x[1])/2)

    def test_independent_activity_head(self):
        y=np.tile(np.arange(5),12);x=np.stack([y>0,y==0],axis=1).astype(float)
        r=np.tile([0.,1.],(20,1));m=fit_activity(x,y,x,y,r)
        p=m.predict(x)
        self.assertEqual(p.shape,(len(y),2))
        self.assertGreater(p[y>0,1].mean(),p[y==0,1].mean())

    def test_active_only_backbone_and_heads(self):
        torch.set_num_threads(1)
        y=np.tile(np.arange(5),8);x=np.random.default_rng(8).normal(size=(len(y),96)).astype(np.float32)
        enc,f,sy=fit_motor_encoder([dict(z=x,ok=np.ones(len(x),bool),truth=y)],epochs=1,seed=8)
        self.assertEqual(set(sy),{1,2,3,4});self.assertEqual(len(f),(y>0).sum())
        q= motor_features(enc,x,np.ones(len(x),bool))
        pooled,local=fit_motor_heads(f,sy,q[y>0],y[y>0])
        self.assertEqual(pooled.predict(q).shape,(len(x),4));np.testing.assert_allclose(local.predict(q).sum(1),1,atol=1e-6)

    def test_motor_weight_and_temperature(self):
        y=np.tile(np.arange(1,5),4);p=np.eye(4)[y-1];bad=np.eye(4)[y%4]
        self.assertEqual(choose_motor_weight(y,p,bad),0.)
        self.assertGreaterEqual(choose_motor_weight(y,bad,p),.5)
        t=motor_temperature(y,p);np.testing.assert_allclose(temperature4(p,t).sum(1),1.)

    def test_stage_one_controls_forced_state(self):
        a=np.array([.49,.51,.7]);q=np.eye(4)[[0,1,3]]
        np.testing.assert_equal(forced_states(a,q),[0,2,4])

    def test_confirmation_resets_on_class_change_or_gap(self):
        p=np.array([1,1,2,2,-1,2,2,0,3,3,3])
        np.testing.assert_equal(confirm_candidates(p,2),[-1,1,-1,2,-1,-1,2,0,-1,3,3])
        np.testing.assert_equal(confirm_candidates(p,3),[-1,-1,-1,-1,-1,-1,-1,0,-1,-1,3])

    def test_shift_and_motor_confidence(self):
        a=np.array([.82,.82,.95,.10,.95])
        q=np.array([[.9,.05,.025,.025]]*4+[[.4,.2,.2,.2]])
        s=np.array([0,1,-1,0,0])
        pol=dict(enabled=True,activity=.8,class_conf=.6,shift_margin=.1,shift_enabled=True,dwell=1)
        np.testing.assert_equal(candidate_states(a,q,s,pol),[1,-1,-1,0,-1])

    def test_full_timeline_invalid_window_resets(self):
        ok=np.array([True,True,False,True,True]);a=np.full(4,.95);q=np.tile(np.eye(4)[0],(4,1))
        pol=dict(enabled=True,activity=.7,class_conf=.6,shift_margin=0.,shift_enabled=True,dwell=2)
        np.testing.assert_equal(decode_timeline(a,q,np.zeros(4,int),ok,pol),[-1,1,-1,-1,1])

    def _calibration(self,impossible=False):
        rows=[]
        for group in (0,1):
            y=np.tile([0,0,1,1,2,2,3,3,4,4],10)
            a=np.where(y==0,1. if impossible else (.82 if group==1 else .20),.97)
            q=np.eye(4)[np.maximum(y-1,0)];s=np.tile([0,1],len(y)//2)
            rows.append(dict(a=a,q=q,strata=s,ok=np.ones(len(y),bool),truth=y,group=group))
        for g in (2,3):
            rows.append(dict(a=np.full(40,.2),q=np.tile(np.eye(4)[0],(40,1)),strata=np.tile([0,1],20),
                             ok=np.ones(40,bool),truth=np.full(40,-1),group=g))
        return rows

    def test_worst_group_calibration_constraint(self):
        rows=self._calibration()
        p=choose_dual_policy(rows,dwells=(1,),min_group=3)
        self.assertTrue(p["enabled"]);self.assertLessEqual(p["calibration_worst_idle"],IDLE_BUDGET)
        self.assertLessEqual(p["calibration_worst_rest"],REST_BUDGET)
        self.assertGreater(min(p["calibration_correct_active"]),.5)
        self.assertGreaterEqual(p["activity"],.85)

    def test_infeasible_calibration_fails_closed(self):
        p=choose_dual_policy(self._calibration(True),dwells=(1,),min_group=3)
        self.assertFalse(p["enabled"]);self.assertEqual(p["calibration_correct_active"],[0.,0.])

if __name__=="__main__":unittest.main()
