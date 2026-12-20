import unittest
import tempfile
from pathlib import Path
import numpy as np
from neuroai.command_data import CHANNELS,WINDOW
from neuroai.command_model import describe
from neuroai.reliable_model import fit_reliable,predict_reliable,ReleaseGate,run_policy,select_fusion,select_policy
from neuroai.reliable_stream import ReliableStream,TimestampedInput,LSLReader,connect_lsl,load_reliable_profile
from neuroai.command_benchmark import write

POLICY={"active":.7,"intent":.5,"margin":.1,"dwell":2,"release":.3,"release_windows":2,"cooldown":3}
INTENT=np.array([.8,.1,.05,.05])


class FakeDecoder:
    def __init__(self):self.stopped=False;self.total=0;self.chunks=[]
    def stop(self):self.stopped=True
    def push(self,x,*,start_index):
        assert start_index==self.total
        self.total+=x.shape[1];self.chunks.append(x);return []


class Node:
    def __init__(self,n=0):self.n=n
    def child(self,key):return self
    def child_value(self,key):return CHANNELS[self.n] if key=="label" else "uV"
    def next_sibling(self):return Node(self.n+1)


class Info:
    def type(self):return "EEG"
    def channel_count(self):return len(CHANNELS)
    def nominal_srate(self):return 250
    def desc(self):return Node()


class Inlet:
    def __init__(self):self.closed=False;self.data=[];self.ts=[];self.reset=False
    def info(self,timeout):return Info()
    def pull_chunk(self,timeout,max_samples):return self.data,self.ts
    def close_stream(self):self.closed=True
    def was_clock_reset(self):return self.reset


class ReliableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng=np.random.default_rng(51)
        cls.x=cls.rng.normal(size=(30,17,WINDOW)).astype(np.float32)
        cls.y=np.tile(np.arange(5),6);cls.f=describe(cls.x);cls.m=fit_reliable(cls.f,cls.y)

    def test_fusion_probabilities(self):
        for w in (0.,.5,1.):
            p,a,i=predict_reliable(self.f,self.m,w)
            np.testing.assert_allclose(p.sum(1),1,atol=1e-7)
            np.testing.assert_allclose(p[:,0],1-a)
            np.testing.assert_allclose(i.sum(1),1,atol=1e-7)

    def test_release_to_rearm(self):
        g=ReleaseGate(POLICY)
        self.assertEqual(g.step(.9,INTENT),0);self.assertEqual(g.step(.9,INTENT),1)
        self.assertTrue(all(g.step(.9,INTENT)==0 for _ in range(10)))
        self.assertEqual(g.step(.1,INTENT),0);self.assertEqual(g.step(.1,INTENT),0)
        self.assertEqual(g.step(.9,INTENT),0);self.assertEqual(g.step(.9,INTENT),1)

    def test_invalid_signal_does_not_rearm(self):
        g=ReleaseGate(POLICY)
        g.step(.9,INTENT);g.step(.9,INTENT)
        for _ in range(8):self.assertEqual(g.step(0,INTENT,False),0)
        self.assertTrue(all(g.step(.9,INTENT)==0 for _ in range(5)))

    def test_margin_and_vector_parity(self):
        a=np.array([.9,.9,.9,.9,.1,.1,.9,.9,.9,.9]);i=np.tile(INTENT,(len(a),1))
        ok=np.ones(len(a),bool);g=ReleaseGate(POLICY)
        expected=[g.step(v,z,b) for v,z,b in zip(a,i,ok)]
        actual,_=run_policy(a,i,ok,POLICY)
        np.testing.assert_array_equal(actual,expected)
        g.reset();amb=np.array([.5,.49,.005,.005])
        self.assertEqual(g.step(.95,amb),0);self.assertEqual(g.step(.95,amb),0)

    def test_selection(self):
        truth=np.array([0,0,1,1,1,2,2,3,3,4,4,-1,-1])
        i=np.full((len(truth),4),.05)
        for k,y in enumerate(truth):i[k,max(y-1,0)]=.85
        a=np.where(truth>0,.9,.05)
        records=[{"active":a,"tangent":i,"csp":i,"truth":truth,"ok":np.ones(len(truth),bool)}]
        w,_=select_fusion(records);p,v,n=select_policy(records,w)
        self.assertGreater(n,1);self.assertTrue(v["constraints_met"])
        self.assertLess(p["release"],p["active"])

    def test_profile_serialization_and_chunk_parity(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"profile.json"
            write(path,{"format":"neuroai-reliable-v1","models":{"1":self.m},"weight":.5,"policy":POLICY})
            m,w,p=load_reliable_profile(path,1)
            raw=self.rng.normal(size=(17,900)).astype(np.float32)
            d1=ReliableStream(m,w,p,consent=True);d2=ReliableStream(m,w,p,consent=True)
            a=d1.push(raw,start_index=0);b=d2.push(raw[:,:271],start_index=0)+d2.push(raw[:,271:],start_index=271)
            self.assertEqual([x["command"] for x in a],[x["command"] for x in b])
            np.testing.assert_allclose([x["scores"] for x in a],[x["scores"] for x in b])
            d2.stop();self.assertEqual(d2.push(raw,start_index=900),[])

    def test_no_future_samples(self):
        raw=self.rng.normal(size=(17,900)).astype(np.float32)
        a=ReliableStream(self.m,.5,POLICY,consent=True).push(raw,start_index=0)
        raw[:,375:]*=20
        b=ReliableStream(self.m,.5,POLICY,consent=True).push(raw,start_index=0)
        np.testing.assert_allclose(a[0]["scores"],b[0]["scores"])

    def test_timestamp_reorder_units(self):
        d=FakeDecoder();inp=TimestampedInput(d,CHANNELS[::-1],["V"]*17,250,consent=True)
        x=np.tile(np.arange(17),(3,1))/1e6
        inp.push(x,[1,1.004,1.008])
        np.testing.assert_allclose(d.chunks[0][:,0],np.arange(16,-1,-1))
        with self.assertRaises(ValueError):inp.push(x,[1.02,1.024,1.028])
        self.assertTrue(d.stopped)

    def test_metadata_and_consent(self):
        d=FakeDecoder()
        with self.assertRaises(PermissionError):TimestampedInput(d,CHANNELS,["uV"]*17,250)
        with self.assertRaises(ValueError):TimestampedInput(d,CHANNELS,["unknown"]*17,250,consent=True)
        with self.assertRaises(ValueError):TimestampedInput(d,CHANNELS,["uV"]*17,160,consent=True)
        with self.assertRaises(PermissionError):connect_lsl("x",d)
        with self.assertRaises(PermissionError):ReliableStream(self.m,.5,POLICY)

    def test_bad_timestamp_stops(self):
        d=FakeDecoder();inp=TimestampedInput(d,CHANNELS,["uV"]*17,250,consent=True)
        with self.assertRaises(ValueError):inp.push(np.zeros((2,17)),[0,0])
        self.assertTrue(d.stopped)

    def test_lsl_watchdog(self):
        fake=Inlet();d=FakeDecoder();now=[0.]
        r=LSLReader(fake,d,consent=True,clock=lambda:now[0])
        fake.data=np.zeros((2,17));fake.ts=[2,2.004]
        r.poll();self.assertEqual(d.total,2)
        fake.data=[];fake.ts=[];now[0]=1.1
        with self.assertRaises(TimeoutError):r.poll()
        self.assertTrue(fake.closed and d.stopped);self.assertEqual(r.poll(),[])

    def test_lsl_clock_reset(self):
        fake=Inlet();d=FakeDecoder();r=LSLReader(fake,d,consent=True)
        fake.reset=True
        with self.assertRaises(RuntimeError):r.poll()
        self.assertTrue(fake.closed and d.stopped)


if __name__=="__main__":unittest.main()
