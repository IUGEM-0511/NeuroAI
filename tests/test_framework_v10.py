import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from neuroai.api import InputSpec,ResearchSession,Decision,open_lsl_session,decision_from_row
from neuroai.command_data import CHANNELS,RATE,WINDOW
from neuroai.command_model import describe
from neuroai.adaptive_model import fit_adaptive
from neuroai.adaptive_stream import AdaptiveStream
from neuroai.hybrid_stream import HybridStream
from neuroai.hybrid_model import initialize
from neuroai.dashboard import DEFAULT_POLICY,server_for,DashboardSession,synthetic_decoder
from neuroai.reliable_stream import TimestampedInput


class FrameworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(888)
        x=rng.normal(size=(42,17,WINDOW)).astype(np.float32)
        m=fit_adaptive(describe(x),np.tile(np.arange(-2,5),6))
        cls.model=m;cls.rng=rng
        cls.policy=DEFAULT_POLICY.copy()
        cls.config={"classification_neural_weight":.25,"command_neural_weight":.0,
                    "policy":{**DEFAULT_POLICY,"intent":.4}}

    def decoder(self,experimental=False):
        return HybridStream((self.model,.5,0.,self.policy),initialize(13),self.config,
                            consent=True,preserve_v08_gate=not experimental)

    def test_consent_and_montage(self):
        with self.assertRaises(PermissionError):ResearchSession(self.decoder(),InputSpec())
        with self.assertRaises(PermissionError):ResearchSession.from_profiles("nonexistent","nonexistent",1,InputSpec())
        with self.assertRaises(PermissionError):open_lsl_session("device","no","no",1)
        with self.assertRaises(ValueError):InputSpec(channels=CHANNELS[:-1],units=("uV",)*16)
        with self.assertRaises(ValueError):InputSpec(rate=256)

    def test_default_gate_and_result_contract(self):
        dec=self.decoder();old=AdaptiveStream(self.model,.5,0.,self.policy,consent=True)
        x=self.rng.normal(size=(1000,17)).astype(np.float32)
        with ResearchSession(dec,InputSpec(),consent=True) as session:
            a=session.push(x[:323],np.arange(323)/250)+session.push(x[323:],np.arange(323,1000)/250)
            b=old.push(x.T,start_index=0)
            self.assertEqual([e.virtual_command for e in a],
                             [None if r["command"]==0 else r["label"] for r in b])
            self.assertTrue(all(isinstance(e,Decision) for e in a))
            self.assertTrue(all(len(e.scores)==5 for e in a))
            self.assertEqual(dec.config["policy"],self.policy)
            self.assertEqual(self.decoder(True).config["policy"]["intent"],.4)
        self.assertTrue(dec.stopped)

    def test_reordered_units_parity(self):
        x=self.rng.normal(size=(500,17)).astype(np.float32)
        a=ResearchSession(self.decoder(),InputSpec(),consent=True)
        b=ResearchSession(self.decoder(),InputSpec(CHANNELS[::-1],("mV",)*17),consent=True)
        ra=a.push(x,np.arange(500)/RATE)
        rb=b.push(x[:,::-1]/1000,np.arange(500)/RATE)
        np.testing.assert_allclose([r.scores for r in ra],[r.scores for r in rb],atol=2e-6)
        a.close();b.close()

    def test_discontinuity_stop_and_no_restart(self):
        s=ResearchSession(self.decoder(),InputSpec(),consent=True)
        s.push(np.zeros((10,17)),np.arange(10)/RATE)
        with self.assertRaises(ValueError):s.push(np.zeros((1,17)),[1.])
        self.assertTrue(s.closed and s.decoder.stopped)
        with self.assertRaises(RuntimeError):s.push(np.zeros((1,17)),[1.004])

    def test_rolling_rate_small_packets(self):
        s=ResearchSession(self.decoder(),InputSpec(),consent=True)
        for j in range(50):s.push(np.zeros((1,17)),[j*.0046])
        with self.assertRaises(ValueError):s.push(np.zeros((1,17)),[50*.0046])
        self.assertTrue(s.closed)
        # Existing LSL timestamp adapter checks the rolling rate too.
        dec=self.decoder();a=TimestampedInput(dec,CHANNELS,["uV"]*17,250,consent=True)
        for j in range(50):a.push(np.zeros((1,17)),[j*.0046])
        with self.assertRaises(ValueError):a.push(np.zeros((1,17)),[50*.0046])
        self.assertTrue(dec.stopped)

    def test_nonfinite_and_malformed(self):
        s=ResearchSession(self.decoder(),InputSpec(),consent=True)
        x=np.zeros((1,17));x[0,0]=np.nan
        with self.assertRaises(ValueError):s.push(x,[0.])
        self.assertTrue(s.closed)
        s=ResearchSession(self.decoder(),InputSpec(),consent=True,max_packet_samples=2)
        with self.assertRaises(ValueError):s.push(np.zeros((3,17)),np.arange(3)/RATE)
        self.assertTrue(s.closed)

    def test_rejected_output_never_command(self):
        r={"end_sample":375,"t":1.5,"command":1,"label":"left","scores":None,"valid":False,"processing_ms":1}
        d=decision_from_row(r)
        self.assertIsNone(d.virtual_command);self.assertFalse(d.signal_valid)

    def test_transfer_fit_excludes_target(self):
        from unittest.mock import patch
        from neuroai.framework_benchmark import fit_fold
        rows=[(s,(np.full((2,1),s),np.full((2,1),s)),np.array([0,1]),
               (np.full((1,1),s),np.full((1,1),s)),np.array([0])) for s in range(1,10)]
        with patch("neuroai.framework_benchmark.fit_hierarchy",side_effect=["pooled","personal"]) as fit:
            a,b,n,small=fit_fold(rows,4)
            np.testing.assert_array_equal(np.unique(fit.call_args_list[0].args[0][0]),[1,2,3,5,6,7,8,9])
            np.testing.assert_array_equal(fit.call_args_list[1].args[0][0],[[4]])
            self.assertEqual((a,b,n,small),("pooled","personal",16,1))

    def test_packaged_dashboard(self):
        from importlib.resources import files
        p=files("neuroai").joinpath("resources","signal_lab.html").read_text()
        from neuroai import __version__
        self.assertIn("v"+__version__,p)
        self.assertIn("NeuroAI Signal Lab",p)

if __name__=="__main__":unittest.main()
