import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from neuroai.command_data import CHANNELS,WINDOW,STEP,quality,stream_truth,epochs_at
from neuroai.command_model import (describe,fit_hierarchy,predict_hierarchy,fit_binary,binary_probs,
                                   choose_gate,CommandGate)
from neuroai.command_stream import StreamDecoder
from neuroai.command_demo import render,synthetic


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r=np.random.default_rng(23)
        cls.x=r.normal(size=(30,17,WINDOW)).astype(np.float32)
        cls.y=np.tile(np.arange(5),6)
        cls.f=describe(cls.x)
        cls.model=fit_hierarchy(cls.f,cls.y)

    def test_descriptors(self):
        c,p=self.f
        self.assertEqual(c.shape,(30,5,17,17))
        self.assertTrue(np.all(np.linalg.eigvalsh(c)>0))
        self.assertTrue(np.isfinite(p).all())

    def test_five_state_probabilities(self):
        p,a,i=predict_hierarchy(self.f,self.model)
        self.assertEqual(p.shape,(30,5))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-7)
        np.testing.assert_allclose(p[:,0],1-a)
        np.testing.assert_allclose(p[:,1:],a[:,None]*i)

    def test_binary_three_channel(self):
        x=self.x[:,:3]
        f=describe(x,average_reference=False)
        y=np.arange(len(x))%2
        p=binary_probs(f,fit_binary(f,y,.1,"covariance"))
        self.assertEqual(p.shape,(len(x),2))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-7)

    def test_signal_quality(self):
        bad=self.x[:3].copy();bad[1]=0;bad[2,0,0]=np.nan
        np.testing.assert_array_equal(quality(bad),[True,False,False])

    def test_scoring_labels_do_not_cross_cue(self):
        ends=np.array([375,500,625,1000,1500,1625,2375])
        z=stream_truth(ends,np.array([0,2000]),np.array([2,1]),np.array([False,True]))
        np.testing.assert_array_equal(z,[0,0,-1,2,2,-1,-1])

    def test_gate_dwell_cooldown_and_reset(self):
        g=CommandGate(.8,.5,dwell=2,cooldown=3);i=np.array([.8,.1,.05,.05])
        self.assertEqual(g.step(.95,i),0)
        self.assertEqual(g.step(.95,i),1)
        for _ in range(3):self.assertEqual(g.step(.95,i),0)
        self.assertEqual(g.step(.95,i),0)
        self.assertEqual(g.step(.1,i),0)
        self.assertEqual(g.step(.95,i),0)
        self.assertEqual(g.step(.95,i,False),0)

    def test_gate_selection_on_validation(self):
        a=np.array([.99,.1,.99,.99]);i=np.array([[.3,.3,.2,.2],[.8,.1,.05,.05],[.9,.05,.03,.02],[.1,.8,.05,.05]])
        g=choose_gate(a,i,np.array([0,0,1,2]))
        self.assertEqual(g["validation_idle_candidate_rate"],0)

    def test_chunk_stream_parity_and_stop(self):
        raw=np.random.default_rng(8).normal(size=(17,1250)).astype(np.float32)
        gate={"active":.8,"intent":.5}
        a=StreamDecoder(self.model,gate,CHANNELS,250,consent=True)
        b=StreamDecoder(self.model,gate,CHANNELS,250,consent=True)
        whole=a.push(raw,start_index=0)
        parts=[]
        for start,stop in [(0,200),(200,471),(471,880),(880,1250)]:
            parts+=b.push(raw[:,start:stop],start_index=start)
        self.assertEqual([w["end_sample"] for w in whole],[w["end_sample"] for w in parts])
        np.testing.assert_allclose([w["scores"] for w in whole],[w["scores"] for w in parts])
        b.stop();self.assertEqual(b.push(raw,start_index=1250),[])
        b.resume()
        with self.assertRaises(ValueError):b.push(raw,start_index=3)
        self.assertTrue(b.stopped)

    def test_future_signal_cannot_change_prediction(self):
        raw=np.random.default_rng(9).normal(size=(17,900)).astype(np.float32)
        model=self.model;gate={"active":.8,"intent":.5}
        a=StreamDecoder(model,gate,CHANNELS,250,consent=True)
        b=StreamDecoder(model,gate,CHANNELS,250,consent=True)
        q=a.push(raw,start_index=0)
        raw[:,375:]+=100
        r=b.push(raw,start_index=0)
        np.testing.assert_allclose(q[0]["scores"],r[0]["scores"])

    def test_consent_and_montage(self):
        gate={"active":.8,"intent":.5}
        with self.assertRaises(ValueError):StreamDecoder(self.model,gate,CHANNELS,250)
        with self.assertRaises(ValueError):StreamDecoder(self.model,gate,CHANNELS[::-1],250,consent=True)
        with self.assertRaises(ValueError):StreamDecoder(self.model,gate,CHANNELS,80,consent=True)

    def test_demo_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"demo.html";render(synthetic(),p);s=p.read_text()
            self.assertIn("NOT measured EEG",s);self.assertNotIn("__PAYLOAD__",s)
            self.assertIn("No live device connected",s);self.assertNotIn("https://",s)


if __name__=="__main__":unittest.main()
