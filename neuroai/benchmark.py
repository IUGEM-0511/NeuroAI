"""Real-data v0.2.0 benchmark with predeclared development and blind holdout subjects."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut

from .benchmark_models import MOTOR_CHANNELS, candidate_models, features

RUNS = (4, 8, 12)
DEV = tuple(range(1, 16))
HOLDOUT = tuple(range(16, 21))
SEED = 42
DATA_URL = "https://physionet.org/content/eegmmidb/1.0.0/"
THRESHOLD_UV = 500.0

@dataclass
class RealData:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    fs: float
    files: list
    counts: list


def load_real(cache):
    import mne
    from mne.datasets import eegbci
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    x, y, subjects, files, counts = [], [], [], [], []
    fs = 160.0
    for s in DEV + HOLDOUT:
        subject_count = Counter()
        paths = eegbci.load_data(s, list(RUNS), path=cache, update_path=False, verbose="ERROR")
        for run, path in zip(RUNS, paths):
            raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
            eegbci.standardize(raw)
            raw.pick(list(MOTOR_CHANNELS)).reorder_channels(list(MOTOR_CHANNELS))
            if float(raw.info["sfreq"]) != fs:
                raise ValueError(f"Unexpected sample rate for participant {s}, run {run}.")
            events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR")
            epoch = mne.Epochs(raw, events, event_id={"T1":1,"T2":2}, tmin=.5, tmax=2.5,
                               baseline=None, preload=True, verbose="ERROR")
            data = epoch.get_data() * 1e6
            labels = epoch.events[:, 2] - 1
            keep = np.isfinite(data).all(axis=(1,2)) & (np.ptp(data, axis=-1).max(axis=1) <= THRESHOLD_UV)
            data, labels = data[keep], labels[keep]
            subject_count.update({"annotated_trials": len(events), "usable_trials": len(data),
                                  "rejected_trials": len(events)-len(data),
                                  "left": int((labels==0).sum()), "right": int((labels==1).sum())})
            x.extend(data); y.extend(labels); subjects.extend([s]*len(data))
            files.append({"recording": f"S{s:03d}/S{s:03d}R{run:02d}.edf",
                          "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                          "bytes": Path(path).stat().st_size})
        counts.append({"subject": f"S{s:03d}", **dict(subject_count)})
        if not subject_count["left"] or not subject_count["right"]:
            raise ValueError(f"Participant {s} has insufficient class coverage.")
        print(f"S{s:03d}: {subject_count['usable_trials']} usable / {subject_count['annotated_trials']} annotated", flush=True)
    return RealData(np.asarray(x), np.asarray(y), np.asarray(subjects), fs, files, counts)


def _scores(y, p, groups):
    rows = []
    for subject in sorted(set(groups)):
        mask = groups == subject
        rows.append({"subject": f"S{int(subject):03d}", "trials": int(mask.sum()),
                     "balanced_accuracy": float(balanced_accuracy_score(y[mask], p[mask])),
                     "accuracy": float(accuracy_score(y[mask], p[mask]))})
    per_subject = [r["balanced_accuracy"] for r in rows]
    return {"accuracy": float(accuracy_score(y, p)),
            "pooled_balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "mean_subject_balanced_accuracy": float(np.mean(per_subject)),
            "std_subject_balanced_accuracy": float(np.std(per_subject, ddof=1)) if len(rows)>1 else None,
            "confusion_matrix": confusion_matrix(y,p,labels=[0,1]).tolist(),
            "n_trials": len(y), "n_subjects": len(rows), "per_subject": rows}


def _fit(model, X, y):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    return sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def evaluate(data):
    """Dev LOSO comparison, select on dev only, then score fixed unseen people."""
    y, subjects = data.y, data.subjects
    dev = np.isin(subjects, DEV)
    hold = np.isin(subjects, HOLDOUT)
    if set(subjects[dev]) != set(DEV) or set(subjects[hold]) != set(HOLDOUT) or not np.all(dev | hold):
        raise ValueError("The benchmark requires the fixed 15/5 participant split.")
    assert not set(subjects[dev]) & set(subjects[hold])
    for group in set(subjects):
        if set(y[subjects==group]) != {0,1}: raise ValueError("Both labels required per participant.")
    # Independent fixed feature transforms; no estimator fits to held-out participants.
    # Holdout feature extraction is deliberately deferred until selection is finished.
    fdev = features(data.x[dev], data.fs)
    yd, gd = y[dev], subjects[dev]
    specifications = candidate_models()
    results = {}
    for name, (kind, estimator) in specifications.items():
        preds = np.full(len(yd), -1)
        convergence = 0
        for train, val in LeaveOneGroupOut().split(fdev[kind], yd, gd):
            assert not set(gd[train]) & set(gd[val])
            model = clone(estimator)
            convergence += _fit(model, fdev[kind][train], yd[train])
            preds[val] = model.predict(fdev[kind][val])
        assert np.all(preds >= 0)
        results[name] = _scores(yd, preds, gd)
        results[name]["convergence_warnings"] = convergence
        print(f"Development {name}: {results[name]['mean_subject_balanced_accuracy']:.1%}", flush=True)
    order = [name for name in specifications if name != "majority"]
    winner = max(order, key=lambda name: results[name]["mean_subject_balanced_accuracy"])
    fhold = features(data.x[hold], data.fs)
    holdout_results = {}
    trained = None
    for name in dict.fromkeys(["majority", "bandpower_lr_3ch", winner]):
        kind, model = specifications[name]
        convergence = _fit(model, fdev[kind], yd)
        preds = model.predict(fhold[kind])
        holdout_results[name] = _scores(y[hold], preds, subjects[hold])
        holdout_results[name]["convergence_warnings"] = convergence
        if name == winner:
            trained = {"model_name": name, "feature_kind": kind, "estimator": model,
                       "channels": MOTOR_CHANNELS, "sample_rate_hz": data.fs,
                       "epoch_seconds": [.5,2.5], "labels": {0:"left",1:"right"}}
        print(f"Holdout {name}: {holdout_results[name]['mean_subject_balanced_accuracy']:.1%}", flush=True)
    return {"development": results, "selected_model": winner, "holdout": holdout_results}, trained


def main():
    import mne
    import joblib
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data")
    parser.add_argument("--output", default="reports/v0.2.0")
    args = parser.parse_args()
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)
    data = load_real(args.cache)
    scores, trained = evaluate(data)
    result = {"version":"0.2.0", "dataset":DATA_URL, "dataset_version":"1.0.0",
              "source":"REAL HUMAN EEG (public PhysioNet EEGMMIDB)", "sampling_hz":data.fs,
              "channels": list(MOTOR_CHANNELS), "runs":list(RUNS), "epoch_seconds":[.5,2.5],
              "gross_artifact_peak_to_peak_uv":THRESHOLD_UV, "seed":SEED,
              "development_subjects":[f"S{s:03d}" for s in DEV],
              "holdout_subjects":[f"S{s:03d}" for s in HOLDOUT],
              "n_subjects":len(DEV)+len(HOLDOUT), "n_recordings":len(data.files),
              "n_annotated_trials":sum(c["annotated_trials"] for c in data.counts),
              "n_usable_trials":len(data.y),
              "n_rejected_trials":sum(c["rejected_trials"] for c in data.counts),
              "label_counts":{"left":int((data.y==0).sum()),"right":int((data.y==1).sum())},
              "participant_counts":data.counts, "recordings":data.files,
              "versions":{"python":platform.python_version(),"mne":mne.__version__,
                          "numpy":np.__version__,"scipy":scipy.__version__,"scikit-learn":sklearn.__version__},
              "selection_rule":"Highest mean participant balanced accuracy on 15-person development LOSO; null excluded. No holdout selection or tuning.",
              **scores}
    (dest/"metrics.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    joblib.dump(trained, dest/"model.joblib")  # local, never commit or load untrusted files
    if scores["selected_model"] == "csp_lda_9ch":
        from .inference import export_csp
        export_csp(trained, dest/"model_parameters.json")
    from .benchmark_report import render_benchmark
    render_benchmark(result, dest/"report.html")
    print(f"Results: {dest/'metrics.json'}\nLocal trained model: {dest/'model.joblib'}", flush=True)


if __name__ == "__main__":
    main()
