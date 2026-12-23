import unittest
import numpy as np
from neuroai import module_synchrony as s,synchrony_rest_data as rest,delayed_intent as old
from neuroai import module_synchrony_benchmark as bench

def row(motion,direction,ok=None,tick=None):
    n=len(motion)
    return dict(motion=np.asarray(motion,float),direction=np.asarray(direction,float),
      ok=np.ones(n,bool) if ok is None else np.asarray(ok,bool),tick=np.arange(n) if tick is None else np.asarray(tick))

def trialrow(person,date,head,scores,labels):
    n=len(scores)
    return dict(person=person,date=date,run=0,domain="zhou",ok=np.ones(n,bool),
        y=np.asarray(labels),trial=np.arange(n)*3+1,tick=np.arange(n)*8,
        **{head:np.asarray(scores,float)})

class Synchrony(unittest.TestCase):
    def test_same_time_matches_reference(self):
        rng=np.random.default_rng(50)
        r=row(rng.random(500),rng.random(500),rng.random(500)>.1,np.cumsum(rng.choice([1,3],500,p=[.9,.1])))
        for mt,dt in ((.60,.60),(.85,.92),(.45,.55)):
            np.testing.assert_array_equal(s.synchronize(r,mt,dt,0),old.baseline(r,mt,dt))
    def test_left_module_lag_recovers(self):
        # Motion confirms on 1, left side confirms one hop later on 2.
        r=row([.85,.85,.72,.72],[.44,.19,.18,.19])
        self.assertEqual(s.synchronize(r,.8,.8,0).tolist(),[0,0,0,0])
        self.assertEqual(s.synchronize(r,.8,.8,1).tolist(),[0,0,1,0])
    def test_right_module_lag_recovers(self):
        r=row([.74,.81,.85,.72],[.85,.85,.75,.72])
        self.assertEqual(s.synchronize(r,.8,.8,1).tolist(),[0,0,2,0])
    def test_no_future_leak(self):
        r=row([.85,.85,.72],[.44,.19,.18])
        z=s.synchronize(r,.8,.8,2)
        for n in range(1,len(z)+1):
            a={k:v[:n] for k,v in r.items()}
            np.testing.assert_array_equal(s.synchronize(a,.8,.8,2),z[:n])
    def test_gap_resets(self):
        r=row([.85,.85,.72],[.44,.19,.18],tick=[0,1,3])
        self.assertEqual(s.synchronize(r,.8,.8,2).tolist(),[0,0,0])
    def test_quality_resets(self):
        r=row([.85,.85,.72,.72],[.44,.19,.18,.19],ok=[1,1,0,1])
        self.assertFalse(s.synchronize(r,.8,.8,2).any())
    def test_opposing_direction_resets(self):
        r=row([.86,.86,.72,.72],[.19,.91,.19,.19])
        self.assertFalse(s.synchronize(r,.8,.8,2).any())
    def test_floor_vetoes_stale_motion(self):
        r=row([.85,.86,.50],[.44,.19,.18])
        self.assertFalse(s.synchronize(r,.8,.8,2).any())
    def test_too_old(self):
        r=row([.85,.85,.72,.72,.72],[.44,.44,.44,.19,.18])
        self.assertFalse(s.synchronize(r,.8,.8,2).any())
    def test_abstention(self):
        self.assertEqual(s.commands([row([1,1],[1,1])],None)[0].tolist(),[0,0])
    def test_no_label_needed(self):
        self.assertEqual(s.synchronize(row([.9,.9],[.9,.9]),.8,.8,2).tolist(),[0,2])
    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):s.synchronize(row([.9],[.9]),.7,.7,3)
    def test_nan_fails_closed(self):
        r=row([.9,.9,np.nan,.9],[.9,.9,.9,.9])
        self.assertEqual(s.synchronize(r,.8,.8,2).tolist(),[0,2,0,0])
    def test_disjoint_whole_trial_groups(self):
        r=dict(domain="zhou",trial=np.repeat([1,2,4,5,7,8,10,11],3),tick=np.arange(24))
        a=[s.history_partition(r,i) for i in range(3)]
        self.assertEqual(sum(len(x["tick"]) for x in a),24)
        self.assertEqual(len(set().union(*(set(x["tick"]) for x in a))),24)
        for x in a:self.assertEqual(len(set(x["trial"]//3%3)),1)
    def test_calibration_fallback_insufficient_dates(self):
        r=trialrow("a",1,"motion",[.2,.4,.6,.8],[0,3,1,2])
        p,f=s.params(s.trial_scores([r],"motion",(0,1,2,3),(1,2)))
        self.assertEqual(p,s.IDENTITY);self.assertFalse(f)
    def test_calibration_monotone(self):
        a=[trialrow("a",j,"motion",[.6,.6,.7,.7],[0,3,1,2]) for j in (1,2)]
        p,f=s.params(s.trial_scores(a,"motion",(0,1,2,3),(1,2)))
        self.assertTrue(f);self.assertGreater(p[0],0)
        r=row([.2,.5,.8,np.nan],[.2,.5,.8,.9])
        z=s.apply(r,{"motion":p,"direction":s.IDENTITY})
        self.assertTrue((np.diff(z["motion"][:3])>0).all());self.assertTrue(np.isnan(z["motion"][-1]))
    def test_heads_require_stability_on_both_days(self):
        names=[h[0] for h in s.rhythm.HEADS]
        rows=[];adv=[]
        for j in (1,2):
            r=trialrow("a",j,"motion",[.45,.45,.55,.55,.45,.45,.55,.55],[0,3,1,2,0,3,1,2])
            r.update({k:r["motion"].copy() for k in names});rows.append(r)
            a=dict(r,motion=np.asarray([.1,.1,.9,.9,.1,.1,.9,.9]));adv.append(a)
        keep,_=s.select_heads(rows,adv);self.assertTrue(keep["motion"])
        self.assertFalse(s.select_heads(rows[:1],adv[:1])[0]["motion"])
        adv[1]=dict(adv[1],motion=1-adv[1]["motion"])
        self.assertFalse(s.select_heads(rows,adv)[0]["motion"])
    def test_paired_timing_no_selection_leak(self):
        r=dict(y=np.array([1,1,1,2,2,2]),trial=np.repeat([1,2],3),tick=np.array([0,1,2,9,10,11]))
        a=[np.array([0,0,1,0,0,0])];b=[np.array([0,1,1,0,2,0])]
        z=bench.timing_pair([r],a,b)
        self.assertEqual(z["1"]["median_paired_first_output_delta_seconds"],-.25)
        self.assertEqual(z["2"]["restored_from_silence"],1)
        self.assertIsNone(z["2"]["median_paired_first_output_delta_seconds"])
    def test_fresh_cohort_separate(self):
        self.assertEqual(bench.FRESH,(6,7,8,9));self.assertTrue(set(bench.FRESH).isdisjoint(range(1,6)))
        self.assertEqual(len(rest.PEOPLE),10)
    def test_gate_rejects_misalignment(self):
        a=dict(person="x",date=0,run=0,tick=np.array([1,2]))
        with self.assertRaises(ValueError):s.gate(a,dict(a,tick=np.array([1,3])),{})

if __name__=="__main__":unittest.main()
