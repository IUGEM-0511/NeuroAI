import unittest
import numpy as np
from neuroai import intent_stage as s,intent_stage_data as d

def row(a,k,v,fs=500):return dict(sample=str(a),onset=str(a/fs),trial_type=k,value=str(v),duration="n/a")

def go_rows():
    z=[row(0,"task start",9)]
    for i in range(60):
        a=3000+4000*i;z.append(row(a,"cue",1))
        if i%3==0:z.extend([row(a+900,"go",2),row(a+1100,"button press",5)])
        elif i%3==1:z.append(row(a+900,"no-go",4))
    return z+[row(3000+60*4000,"task end",10)]

def stage_example(n=36,people=(1,2,3),seed=4):
    rng=np.random.default_rng(seed);k=np.resize(["rest","imagery","execution"],n)
    w=rng.normal(size=(n,3,7,5));w[k=="execution",2,:3,1]+=1
    return dict(windows=w,condition=k,person=np.repeat(people,n//len(people)),run=np.zeros(n,int),trial=np.arange(n),source=np.full(n,"test"),delay=np.full(n,-1.),button=np.full(n,-1))

class StageTest(unittest.TestCase):
    def test_go_trial_ground_truth(self):
        z=d.go_trials(go_rows(),250000)
        self.assertEqual(len(z),60);self.assertEqual({a[1] for a in z},{"go","nogo","cue_only"})
        for i,k,pre,prep,post,button,delay in z:
            self.assertLessEqual(pre+500,prep);self.assertLessEqual(prep+500,post)
            self.assertEqual(button>=0,k=="go")
    def test_go_clock_rejected(self):
        z=go_rows();z[3]["onset"]="0"
        with self.assertRaises(ValueError):d.go_trials(z,250000)
    def test_go_missing_end(self):
        with self.assertRaises(ValueError):d.go_trials(go_rows()[:-1],250000)
    def test_wrong_code(self):
        z=go_rows();z[2]["value"]="4"
        with self.assertRaises(ValueError):d.go_trials(z,250000)
    def test_anticipation_no_target_crossing(self):
        z=go_rows();z[2]=row(3400,"go",2)
        self.assertEqual(len(d.go_trials(z,250000)),59)
    def test_wair_no_previous_trial(self):
        z=[]
        for i in range(120):
            a=3122+6244*i;k=("rest","right_hand","left_hand")[i%3]
            r=row(a,k,i%3,1024);r["duration"]="3";z.append(r)
        a,k=d.wair_trials(z,6244*120)
        self.assertEqual(len(a),120)
    def test_wair_wrong_epoch_rejected(self):
        z=[]
        for i in range(120):
            r=row(3122+3000*i,("rest","right_hand","left_hand")[i%3],i%3,1024);r["duration"]="3";z.append(r)
        with self.assertRaises(ValueError):d.wair_trials(z,6244*120)
    def test_independent_partition(self):
        r=stage_example()
        with self.assertRaises(ValueError):s.split_people(r,(1,2),(2,3))
        a,b=s.split_people(r,(1,2),(3,));self.assertFalse(set(a["person"])&set(b["person"]))
    def test_missing_cohort(self):
        with self.assertRaises(ValueError):s.split_people(stage_example(),(1,),(2,))
    def test_probe_missing_window(self):
        x=np.array([[0.,1.],[1,0],[0,2],[2,0],[0,3],[3,0]]);m=s.Probe().fit(x,np.array([0,1]*3),np.array([1,1,2,2,3,3]))
        self.assertTrue(np.isnan(m.prob(np.array([[np.nan,0]]))).all())
    def test_residual_insufficient_nonmotor(self):
        r=stage_example();w=r["windows"]
        with self.assertRaises(ValueError):s.ConditionalResidual().fit(w[:,2],w[:,0],np.zeros(len(w),bool),r["person"])
    def test_residual_zero_shapes(self):
        r=stage_example();w=r["windows"];h=s.ConditionalResidual().fit(w[:,2],w[:,0],np.ones(len(w),bool),r["person"])
        self.assertEqual(h.vectors(w[:,2],w[:,0]).shape,(len(w),20))
        self.assertTrue(np.isnan(h.vectors(w[:,2]*np.nan,w[:,0])).all())
    def test_macro_weights(self):
        w=s.weights(np.array([0,0,1,0,1]),np.array([1,1,1,2,2]))
        self.assertAlmostEqual(w[:3].sum(),w[3:].sum());self.assertAlmostEqual(w[:2].sum(),w[2])
    def test_multiclass_independent(self):
        a,b=s.split_people(stage_example(72),(1,2),(3,));m,r=s.multiclass(a,b,[(1,k,(k,)) for k in ("rest","imagery","execution")])
        self.assertEqual(r["n"],24);self.assertEqual(sum(map(sum,r["confusion"])),24)
    def test_complete_missing(self):
        r=stage_example();r["windows"][0,1,2,3]=np.nan
        self.assertFalse(s.complete(r)[0]);self.assertTrue(s.complete(r)[1:].all())
    def test_moving_alignment_and_incomplete(self):
        a=[];k=[];rows=[]
        for j in range(8):
            block=5000+j*36000+np.arange(17)*2000
            a.extend(block/500);k.extend([f"Trigger#{i}" for i in range(1,18)])
            for i,label in zip((0,6,12),("open_close","wrist_rotation","finger_tapping")):
                for b,v in ((i,"rest"),(i+2,label)):
                    r=row(int(block[b]),v,1);r["duration"]="6";rows.append(r)
        # Here every stage is only 4s; do not fabricate 5s windows.
        with self.assertRaises(ValueError):d.moving_markers(a,k,rows,300000)

if __name__=="__main__":unittest.main()
