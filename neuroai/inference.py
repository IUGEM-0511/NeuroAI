"""Portable read-only inference for the verified CSP + LDA research baseline."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from .benchmark_models import MOTOR_CHANNELS


def export_csp(trained, path):
    """Serialize the fitted numerical coefficients, not executable pickle data."""
    if trained["model_name"] != "csp_lda_9ch":
        raise ValueError("Portable export supports the v0.2.0 CSP + LDA model.")
    pipeline = trained["estimator"]
    csp = pipeline.named_steps["csp"]
    lda = pipeline.named_steps["lineardiscriminantanalysis"]
    if lda.classes_.tolist() != [0,1]:
        raise ValueError("Unexpected class order.")
    params = {
        "format": "neuroai-csp-lda-v1", "version":"0.2.0", "model":"csp_lda_9ch",
        "training_subjects":[f"S{s:03d}" for s in range(1,16)],
        "input":{"channels":list(MOTOR_CHANNELS), "sample_rate_hz":160,
                 "samples_per_epoch":321, "units":"microvolts",
                 "epoch_seconds_after_cue":[.5,2.5],"gross_peak_to_peak_uv":500.0},
        "labels":{"0":"left", "1":"right"},
        "csp_filters":csp.filters_.tolist(),
        "lda_coefficients":lda.coef_[0].tolist(),
        "lda_intercept":float(lda.intercept_[0]),
        "caution":"Research-only offline binary cued motor imagery; not a clinical device or general thought reader."
    }
    Path(path).write_text(json.dumps(params,indent=2)+"\n",encoding="utf-8")
    return params


def predict_csp(epochs_uv, parameters):
    """Return labels for quality-screened 321-sample, 9-channel EEG epochs."""
    if parameters.get("format") != "neuroai-csp-lda-v1":
        raise ValueError("Unknown model format.")
    expected = parameters["input"]
    if expected["channels"] != list(MOTOR_CHANNELS) or expected["sample_rate_hz"] != 160 or expected["samples_per_epoch"] != 321:
        raise ValueError("Unexpected model input contract.")
    x = np.asarray(epochs_uv,dtype=float)
    if x.ndim != 3 or x.shape[1:] != (9,321) or not np.isfinite(x).all():
        raise ValueError("Expected finite epochs × 9 channels × 321 samples.")
    if np.any(np.ptp(x,axis=-1) > 500):
        raise ValueError("Epoch fails the benchmark gross-amplitude quality screen.")
    W = np.asarray(parameters["csp_filters"],dtype=float)
    coef = np.asarray(parameters["lda_coefficients"],dtype=float)
    intercept = float(parameters["lda_intercept"])
    if W.shape != (4,9) or coef.shape != (4,) or not np.isfinite(W).all() or not np.isfinite(coef).all() or not np.isfinite(intercept):
        raise ValueError("Invalid model coefficients.")
    filtered = sosfiltfilt(butter(4,[8,30],btype="bandpass",fs=160,output="sos"),x,axis=-1)
    projected = np.einsum("fc,nct->nft",W,filtered)
    var = np.var(projected,axis=-1)
    f = np.log(np.maximum(var / np.maximum(var.sum(axis=-1,keepdims=True),1e-12),1e-12))
    return (f @ coef + intercept > 0).astype(int)
