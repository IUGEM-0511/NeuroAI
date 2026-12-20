import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from neuroai.ensemble import build
from neuroai.external_benchmark import CONFIG, COMMON, predict_transfer
from neuroai.personalization import (features,covariances,calibration_indices,choose_and_fit,candidates,
                                     load_profiles,save_profiles)
from neuroai.replay import RollingBuffer,collect_run
from neuroai.replay_dashboard import render_dashboard


class PersonalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng=np.random.default_rng(42)
        cls.x=rng.normal(size=(24,len(COMMON),240)).astype(np.float32)
        cls.y=np.tile([0,1],12)
        cls.runs=np.repeat([0,1,2],8)
        cls.net=build(CONFIG,len(COMMON)).eval()
        cls.f=features(cls.net,cls.x)

    def test_covariance_spd(self):
        cov=covariances(self.x[:3])
        self.assertEqual(cov.shape,(3,4,17,17))
        self.assertTrue(np.all(np.linalg.eigvalsh(cov)>0))

    def test_frozen_network_parity(self):
        np.testing.assert_allclose(self.f.base,predict_transfer(self.net,self.x),atol=1e-6)

    def test_chronological_budget(self):
        np.testing.assert_array_equal(calibration_indices(self.y,4),np.arange(8))
        np.testing.assert_array_equal(calibration_indices(self.y,None),np.arange(len(self.y)))
        with self.assertRaises(ValueError):calibration_indices(self.y,20)

    def test_fit_and_portable_profile(self):
        ix=np.arange(16)
        profile=choose_and_fit(self.f.subset(ix),self.y[ix],self.runs[ix])
        self.assertEqual(profile["calibration_trials"],16)
        after=self.f.subset(np.arange(16,24))
        p=candidates(after,profile["state"])[profile["choice"]]
        self.assertEqual(p.shape,(8,2))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"profiles.json"
            save_profiles({"full":{"1":profile}},path)
            q=load_profiles(path)["full"]["1"]
            np.testing.assert_allclose(p,candidates(after,q["state"])[q["choice"]],atol=1e-9)

    def test_rolling_buffer(self):
        buf=RollingBuffer(2,4)
        buf.push(np.ones((2,3)))
        with self.assertRaises(ValueError):buf.window()
        buf.push(np.full((2,3),2))
        np.testing.assert_array_equal(buf.window(),[[1,2,2,2],[1,2,2,2]])
        self.assertEqual(buf.received,6)
        with self.assertRaises(ValueError):buf.push(np.zeros((3,2)))

    def test_replay_uses_trailing_window(self):
        rng=np.random.default_rng(0)
        run=SimpleNamespace(fs=250,X=rng.normal(size=(4200,25)),y=np.array([1,2]),
                            trial=np.array([1,2101]),artifacts=np.array([0,1]))
        events,epochs=collect_run(run,3)
        self.assertEqual(len(events),6);self.assertEqual(len(epochs),3)
        self.assertTrue(all(e["state"]=="ready" for e in events[:3]))
        self.assertTrue(all(e["state"]=="artifact_flag" for e in events[3:]))
        # Future beyond first window cannot alter the first processed epoch.
        run.X[1250:]+=50
        _,new=collect_run(run,3)
        np.testing.assert_allclose(new[0],epochs[0],atol=1e-7)

    def test_dashboard_is_local(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"replay.html"
            render_dashboard({"samples":[],"events":[],"duration":0,"sample_rate":25,
                              "subject":1,"run":3,"choice":"frozen","channels":["C3","C4"]},p)
            content=p.read_text()
            self.assertIn("EEG Replay",content)
            self.assertNotIn("__PAYLOAD__",content)
            self.assertNotIn("https://",content)


if __name__=="__main__":unittest.main()
