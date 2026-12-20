import tempfile
import unittest
from pathlib import Path
import numpy as np
from neuroai.benchmark_models import candidate_models, features, MOTOR_CHANNELS
from neuroai.inference import export_csp, predict_csp

class TestPortableInference(unittest.TestCase):
    def test_export_predictions_match(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(40,9,321))
        y=np.repeat([0,1],20)
        spatial=features(x,160)["spatial"]
        _,model=candidate_models()["csp_lda_9ch"]
        model.fit(spatial,y)
        with tempfile.TemporaryDirectory() as d:
            params=export_csp({"model_name":"csp_lda_9ch","estimator":model},Path(d)/"params.json")
            np.testing.assert_array_equal(predict_csp(x,params), model.predict(spatial))
            with self.assertRaises(ValueError): predict_csp(np.zeros((1,3,321)),params)
            bad=x.copy(); bad[0,0,1]=1e6
            with self.assertRaises(ValueError): predict_csp(bad,params)

if __name__ == "__main__": unittest.main()
