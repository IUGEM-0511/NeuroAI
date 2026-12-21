import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import numpy as np
import torch
from neuroai.command_data import WINDOW,CHANNELS
from neuroai.command_model import describe
from neuroai.command_benchmark import write
from neuroai.adaptive_model import fit_adaptive
from neuroai.hybrid_model import CompactEEGNet,preprocess,initialize,fit_net,neural_probs,mix_intent
from neuroai.hybrid_stream import HybridStream,load_hybrid_profile
from neuroai.dashboard import DashboardSession,server_for,synthetic_decoder,DEFAULT_POLICY


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rng=np.random.default_rng(41)
        cls.x=cls.rng.normal(size=(42,len(CHANNELS),WINDOW)).astype(np.float32)
        cls.y=np.tile(np.arange(-2,5),6)
        cls.classical=(fit_adaptive(describe(cls.x),cls.y),.5,.0,DEFAULT_POLICY)
        active=cls.y>0
        cls.net=fit_net(preprocess(cls.x[active]),cls.y[active],epochs=1,batch=12)
        cls.config={"format":"neuroai-hybrid-v1","classification_neural_weight":.25,
                    "command_neural_weight":.25,"policy":DEFAULT_POLICY}

    def test_compact_train_and_scores(self):
        self.assertLess(sum(p.numel() for p in self.net.parameters()),2000)
        p=neural_probs(self.net,self.x)
        self.assertEqual(p.shape,(42,4))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        self.assertTrue((p>=0).all())
        np.testing.assert_allclose(mix_intent(p,p,.5),p)

    def test_window_preprocessing(self):
        p=preprocess(self.x)
        self.assertEqual(p.shape,(42,17,188))
        np.testing.assert_allclose(p,preprocess(self.x*3.5),atol=2e-6)
        with self.assertRaises(ValueError):preprocess(self.x[:,:,:200])
        x=self.x.copy();x[0,0,0]=np.nan
        with self.assertRaises(ValueError):preprocess(x)

    def test_stream_serialization_and_parity(self):
        m,iw,cw,policy=self.classical
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);write(p/"classical.json",{"format":"neuroai-adaptive-v1","models":{"1":m},
                "intent_weight":iw,"classification_risk_weight":cw,"policies":{"1":policy}})
            write(p/"hybrid_config.json",self.config)
            torch.save({"1":self.net.state_dict()},p/"private_neural_weights.pt")
            args=load_hybrid_profile(p/"classical.json",p,1)
            with self.assertRaises(PermissionError):HybridStream(*args)
            a=HybridStream(*args,consent=True);b=HybridStream(*args,consent=True)
            x=self.rng.normal(size=(17,900)).astype(np.float32)
            z=a.push(x,start_index=0);q=b.push(x[:,:425],start_index=0)+b.push(x[:,425:],start_index=425)
            np.testing.assert_allclose([e["scores"] for e in z],[e["scores"] for e in q],atol=1e-6)
            self.assertEqual([e["command"] for e in z],[e["command"] for e in q])
            b.stop();self.assertEqual(b.push(x,start_index=900),[])

    def test_previous_gate_fallback(self):
        from neuroai.adaptive_stream import AdaptiveStream
        m,iw,cw,op=self.classical
        altered={**self.config,"policy":{**DEFAULT_POLICY,"intent":.4}}
        hybrid=HybridStream(self.classical,self.net,altered,consent=True,preserve_v08_gate=True)
        previous=AdaptiveStream(m,iw,cw,op,consent=True)
        x=self.rng.normal(size=(17,1100)).astype(np.float32)
        a=hybrid.push(x,start_index=0);b=previous.push(x,start_index=0)
        self.assertEqual(hybrid.config["policy"],DEFAULT_POLICY)
        self.assertEqual(hybrid.config["command_neural_weight"],0.)
        self.assertEqual([r["command"] for r in a],[r["command"] for r in b])

    def test_no_future_input(self):
        x=self.rng.normal(size=(17,900)).astype(np.float32)
        a=HybridStream(self.classical,self.net,self.config,consent=True).push(x,start_index=0)
        x[:,500:]*=30
        b=HybridStream(self.classical,self.net,self.config,consent=True).push(x,start_index=0)
        np.testing.assert_allclose([e["scores"] for e in a[:2]],[e["scores"] for e in b[:2]],atol=1e-6)
        self.assertEqual([e["command"] for e in a[:2]],[e["command"] for e in b[:2]])

    def test_dashboard_session_stop_reset(self):
        s=DashboardSession(synthetic_decoder())
        d=s.action("step");self.assertEqual(d["elapsed"],.5)
        s.action("step");d=s.action("step");self.assertEqual(len(d["scores"]),5)
        self.assertEqual(len(d["wave"]),4)
        d=s.action("stop");self.assertEqual(d["state"],"stopped")
        self.assertEqual(s.action("step")["elapsed"],1.5)
        d=s.action("reset");self.assertEqual(d["elapsed"],0)
        self.assertEqual(s.action("step")["state"],"running")

    def test_local_http_guard(self):
        s=DashboardSession(synthetic_decoder());http=server_for(s,0)
        t=threading.Thread(target=http.serve_forever,daemon=True);t.start()
        base=f"http://127.0.0.1:{http.server_port}"
        try:
            with urlopen(base+"/",timeout=3) as r:self.assertIn(b"NeuroAI Signal Lab",r.read())
            req=Request(base+"/api/action",data=b'{"action":"step"}',headers={"Content-Type":"application/json"})
            with urlopen(req,timeout=3) as r:self.assertEqual(json.load(r)["elapsed"],.5)
            req=Request(base+"/api/action",data=b'{"action":"stop"}',headers={"Content-Type":"application/json","Origin":"https://example.invalid"})
            with self.assertRaises(HTTPError) as ctx:urlopen(req,timeout=3)
            self.assertEqual(ctx.exception.code,403)
            with self.assertRaises(HTTPError) as ctx:urlopen(base+"/private_neural_weights.pt",timeout=3)
            self.assertEqual(ctx.exception.code,404)
        finally:http.shutdown();http.server_close();t.join(3)


if __name__=="__main__":unittest.main()
