"""Experimental cross-person EEG classification; never a command decoder."""
from dataclasses import dataclass
import numpy as np
from .command_data import CHANNELS, WINDOW, quality
from .command_model import describe, concat, fit_hierarchy, matpow, predict_hierarchy

MIN_REFERENCE_WINDOWS = 30
POWER_FLOOR = .1
PERSONAL_WEIGHT = .5


def _check_features(f):
    c = len(CHANNELS)
    cov, power = (np.asarray(a) for a in f)
    if (cov.ndim != 4 or cov.shape[1:] != (5,c,c)
            or power.shape != (len(cov),5*(c+1)) or not len(cov)
            or not np.isfinite(cov).all() or not np.isfinite(power).all()):
        raise ValueError("Invalid 17-channel EEG descriptors.")
    return cov, power


@dataclass(frozen=True)
class Alignment:
    whitening: np.ndarray
    center: np.ndarray
    scale: np.ndarray


def fit_alignment(f):
    """Fit an unlabeled reference on a calibration recording, never on evaluation data."""
    cov, power = _check_features(f)
    if len(cov) < MIN_REFERENCE_WINDOWS:
        raise ValueError("At least 30 quality-valid reference windows required.")
    return Alignment(matpow(cov.mean(0), -.5), power.mean(0),
                     np.maximum(power.std(0), POWER_FLOOR))


def align(f, ref):
    cov, power = _check_features(f)
    w = ref.whitening
    return ((w @ cov @ w).astype(np.float32),
            np.clip((power-ref.center)/ref.scale, -8., 8.))


def windows_to_features(windows):
    """Input: finite, quality-valid N x 17 x 375 samples in microvolts; fixed montage."""
    x = np.asarray(windows)
    if (x.ndim != 3 or x.shape[1:] != (len(CHANNELS), WINDOW)
            or not len(x) or not quality(x).all()):
        raise ValueError("Expected quality-valid 17 x 375 EEG windows in fixed channel order.")
    return concat([describe(x[i:i+128]) for i in range(0,len(x),128)])


def _aligned_sources(source_features):
    """Each source tuple is (labeled descriptors, labels, independent reference descriptors).

    Reference may overlap source training windows. No target evaluation data is allowed.
    """
    rows = list(source_features)
    if len(rows) < 2:
        raise ValueError("At least two distinct source participants required.")
    parts, labels = [], []
    for f, y, ref in rows:
        f = _check_features(f)
        y = np.asarray(y)
        if y.shape != (len(f[0]),) or not np.isin(y, np.arange(5)).all():
            raise ValueError("Each source needs one valid state label per labeled window.")
        parts.append(align(f, fit_alignment(ref)))
        labels.append(y.astype(int))
    return parts, labels


def fit_aligned_pool(source_features):
    parts, labels = _aligned_sources(source_features)
    return fit_hierarchy(concat(parts), np.concatenate(labels))


def fit_aligned_ensemble(source_features):
    """Fit one aligned hierarchy per source; each source contributes equally."""
    parts, labels = _aligned_sources(source_features)
    return tuple(fit_hierarchy(f,y) for f,y in zip(parts,labels))


@dataclass(frozen=True)
class TransferClassifier:
    """Local-only experimental classifier; scores are not calibrated probabilities.

    Instantiate from an aligned source pool or equal-weight source ensemble and a target calibration reference.
    Optional personal classifier uses labeled calibration windows, never test labels.
    """
    source_model: dict | tuple[dict, ...]
    reference: Alignment
    personal_model: dict | None = None

    @classmethod
    def calibrate(cls, source_model, reference_windows, labeled_windows=None, labels=None,
                  *, consent=False):
        if consent is not True:
            raise ValueError("Explicit authority to process EEG is required.")
        ref = fit_alignment(windows_to_features(reference_windows))
        if (labeled_windows is None) != (labels is None):
            raise ValueError("Supply both labeled windows and labels, or neither.")
        personal = None
        if labeled_windows is not None:
            f = align(windows_to_features(labeled_windows), ref)
            y = np.asarray(labels)
            if y.shape != (len(f[0]),) or not np.isin(y, np.arange(5)).all():
                raise ValueError("Label count does not match windows.")
            personal = fit_hierarchy(f, y)
        return cls(source_model, ref, personal)

    def predict_features(self, features):
        """Five-state scores only; no state, triggers, or physical control."""
        f = align(features, self.reference)
        models = self.source_model
        if isinstance(models, tuple):
            if len(models) < 2:
                raise ValueError("The source ensemble needs at least two models.")
            source = np.mean([predict_hierarchy(f,m)[0] for m in models],axis=0)
        else:
            source = predict_hierarchy(f, models)[0]
        if self.personal_model is None:
            return source
        personal = predict_hierarchy(f, self.personal_model)[0]
        return (1-PERSONAL_WEIGHT)*source + PERSONAL_WEIGHT*personal

    def predict(self, windows):
        return self.predict_features(windows_to_features(windows))
