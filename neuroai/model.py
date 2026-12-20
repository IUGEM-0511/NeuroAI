"""Interpretable band-power baseline with grouped, out-of-fold evaluation."""
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

BANDS = ((8, 13), (13, 30))


def bandpower(x, fs):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1] != 3 or x.shape[-1] < 32 or not np.isfinite(x).all():
        raise ValueError('Expected finite trials × 3 channels × samples (at least 32 samples).')
    if fs < 60:
        raise ValueError('Sampling rate is too low for the selected bands.')
    f, p = welch(x, fs=fs, nperseg=min(int(fs), x.shape[-1]), axis=-1)
    result = []
    for low, high in BANDS:
        mask = (f >= low) & (f < high)
        if not mask.any():
            raise ValueError('Insufficient frequency resolution.')
        result.append(np.log10(np.maximum(p[..., mask].mean(axis=-1), 1e-12)))
    return np.concatenate(result, axis=1)


def evaluate(trials):
    x = bandpower(trials.x, trials.fs)
    y, groups = trials.y, trials.groups
    if len(x) != len(y) or len(y) != len(groups) or set(y) != {0, 1} or len(set(groups)) < 2:
        raise ValueError('Need matching trial labels and at least two groups with both classes overall.')
    pred = np.full(len(y), -1)
    folds = []
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        if len(set(y[train])) != 2 or len(set(y[test])) != 2:
            raise ValueError('Each held-out group and its training set must contain both classes.')
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        model.fit(x[train], y[train])
        pred[test] = model.predict(x[test])
        folds.append({'group': str(groups[test[0]]), 'trials': int(len(test)),
                      'balanced_accuracy': float(balanced_accuracy_score(y[test], pred[test]))})
    assert np.all(pred >= 0)
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            'folds': folds, 'n_trials': len(y), 'n_groups': len(set(groups))}
