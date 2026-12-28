import unittest
import numpy as np
from neuroai import temporal_deconfound as t, temporal_data as d, stability as st
from neuroai import independent_intent_data as dd
def rows(day=1,n=40,seed=1,person=1):
    g=np.random.default_rng(seed);y=np.tile([0,1],n//2);ref=g.normal(0,1,(n,7,5));cur=ref+g.normal(0,.3,ref.shape)
    cur[:,0,1]+=y;cur[:,2,1]-=y
    r=dd.make_rows(cur,ref,ref,y,np.where(y,"MI","OSA"),np.arange(n),np.zeros(n,int),person,day,np.full(n,f"p{person}-d{day}"),np.arange(n)/n,"test",np.zeros(n,int))
    r.update(pre_early=ref.copy(),pre_late=ref.copy(),post_late=cur.copy());return r
class TemporalTest(unittest.TestCase):
    def test_spatial_shape(self):
        self.assertEqual(t.spatial(np.zeros((2,7,5))).shape,(2,20))
    def test_wrong_channels(self):
        with self.assertRaises(ValueError):t.spatial(np.zeros((2,5,5)))
    def test_increment_zero(self):
        a=np.random.default_rng(2).normal(size=(2,7,5));self.assertTrue(np.all(t.paired(a,a)[:,40:]==0))
    def test_invalid_is_not_metadata_signal(self):
        a=np.zeros((2,7,5));b=a.copy();b[0,6,2]=np.nan
        self.assertTrue(np.isnan(t.paired(a,b)[0]).all());self.assertTrue(np.isfinite(t.paired(a,b)[1]).all())
    def test_no_label_in_scoring(self):
        r=rows();m=t.Evidence().fit([r]);a=m.scores(r);r["y"]=1-r["y"];r["task"]=np.full(len(r["y"]),"other")
        for k,v in a.items():np.testing.assert_allclose(v,m.scores(r)[k])
    def test_all_invalid(self):
        r=rows();m=t.Evidence().fit([r]);r["reference"][:]=np.nan
        self.assertTrue(np.isnan(m.scores(r)["invariant"]).all())
    def test_two_dates_required(self):
        r=rows();m=t.Evidence().fit([r]);p,info,_=t.date_selection(r,[rows(2)],m.heads["invariant"])
        self.assertEqual(info["budget"],0);self.assertEqual(info["reason"],"requires_two_monitor_dates")
        np.testing.assert_allclose(p.beta,np.r_[m.heads["invariant"].coef,m.heads["invariant"].bias])
    def test_duplicate_date_rejected(self):
        r=rows();m=t.Evidence().fit([r])
        with self.assertRaises(ValueError):t.date_selection(r,[rows(2),rows(2)],m.heads["invariant"])
    def test_out_of_order_rejected(self):
        r=rows();m=t.Evidence().fit([r])
        with self.assertRaises(ValueError):t.date_selection(r,[rows(3),rows(2)],m.heads["invariant"])
    def test_monitor_labels_charged(self):
        r=rows();m=t.Evidence().fit([r]);_,info,_=t.date_selection(r,[rows(2),rows(3)],m.heads["invariant"])
        self.assertEqual(info["monitor_costs"],[[10,10],[10,10]])
    def test_no_incomplete_monitor_promotion(self):
        r=rows();m=t.Evidence().fit([r]);_,info,_=t.date_selection(r,[rows(2,n=10),rows(3)],m.heads["invariant"])
        self.assertEqual(info["reason"],"incomplete_monitor");self.assertEqual(info["budget"],0)
    def test_net_no_sham_baseline(self):
        a=[dict(sample=str(1500+i*1500),onset=str(6+i*6),duration="5",trial_type="right_hand" if i%2 else "rest",value=str(i%2)) for i in range(30)]
        x,k,tr=d.net_trials(a,50000)
        self.assertEqual(len(x),30)
    def test_net_bad_clock(self):
        a=[dict(sample=str(1500+i*1500),onset=str(6+i*6),duration="5",trial_type="right_hand" if i%2 else "rest",value=str(i%2)) for i in range(30)]
        a[2]["onset"]="0"
        with self.assertRaises(ValueError):d.net_trials(a,50000)
    def test_stieger_no_prior_overlap(self):
        a=[dict(sample=str(5000+i*6000),onset=str(5+i*6),duration="3",triallength="5",trial_type="right_hand" if i%2 else "rest",value=str(i%2)) for i in range(12)]
        x,k,tr=d.stieger_trials(a,100000)
        self.assertEqual(len(x),1) # later pre-window overlaps previous task
    def test_source_exclusions(self):
        self.assertNotIn(20,d.PEOPLE["forenzo2d"])
        self.assertNotIn((3,1,"imagery",3),d.tasks("netbci"))
if __name__=="__main__":unittest.main()
