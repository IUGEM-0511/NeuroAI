"""Fixed candidate models for the v0.2.0 participant-level benchmark."""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import bandpower

MOTOR_CHANNELS = ("FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4")


def features(x, fs):
    """Fixed, per-epoch preprocessing only. No data-dependent fitting here."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1] != len(MOTOR_CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Expected finite trials × nine motor channels × samples.")
    freq, power = welch(x, fs=fs, nperseg=int(fs), axis=-1)
    total = power[..., (freq >= 4) & (freq < 40)].sum(axis=-1)
    all_features = []
    for lo, hi in [(8, 13), (13, 20), (20, 30)]:
        p = power[..., (freq >= lo) & (freq < hi)].sum(axis=-1)
        all_features.extend([np.log10(np.maximum(p, 1e-12)),
                             np.log10(np.maximum(p / np.maximum(total, 1e-12), 1e-12))])
    spectral = np.concatenate(all_features, axis=1)
    spatial = sosfiltfilt(butter(4, [8, 30], btype="bandpass", fs=fs, output="sos"), x, axis=-1)
    return {"baseline": bandpower(x[:, 3:6], fs), "spectral": spectral, "spatial": spatial}


class CSP(TransformerMixin, BaseEstimator):
    """Train-only regularized common spatial patterns (binary classes)."""
    def __init__(self, n_components=4, shrinkage=0.10):
        self.n_components = n_components
        self.shrinkage = shrinkage

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 3 or set(y) != {0, 1}:
            raise ValueError("CSP needs three-dimensional EEG and two classes.")
        if not 0 < self.shrinkage <= 1 or not 1 <= self.n_components <= X.shape[1]:
            raise ValueError("Invalid CSP parameters.")
        X = X - X.mean(axis=-1, keepdims=True)
        cov = X @ X.transpose(0, 2, 1)
        tr = np.trace(cov, axis1=1, axis2=2)
        cov /= np.maximum(tr[:, None, None], 1e-12)
        n = X.shape[1]
        identity = np.eye(n) / n
        means = [(1-self.shrinkage)*cov[y == label].mean(axis=0) + self.shrinkage*identity
                 for label in (0, 1)]
        vals, vecs = eigh(means[0], means[0]+means[1])
        order = np.argsort(np.abs(vals - .5))[::-1][:self.n_components]
        self.filters_ = vecs[:, order].T
        return self

    def transform(self, X):
        projected = np.einsum("fc,nct->nft", self.filters_, X)
        var = np.var(projected, axis=-1)
        return np.log(np.maximum(var / np.maximum(var.sum(axis=-1, keepdims=True), 1e-12), 1e-12))


def candidate_models():
    """Fixed configuration, including a null and the original three-channel baseline."""
    return {
        "majority": ("baseline", DummyClassifier(strategy="most_frequent")),
        "bandpower_lr_3ch": ("baseline", make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=1000, random_state=42))),
        "spectral_lr_9ch": ("spectral", make_pipeline(StandardScaler(), LogisticRegression(
            C=0.3, max_iter=1000, random_state=42))),
        "csp_lda_9ch": ("spatial", make_pipeline(CSP(), LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto"))),
        "spectral_mlp_9ch": ("spectral", make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=0.1, random_state=42,
            max_iter=250, learning_rate_init=0.001, tol=1e-4)))
    }
