# NeuroAI v0.2.0 — Real EEG benchmark

**Data:** PhysioNet EEG Motor Movement/Imagery Dataset, version 1.0.0. This is an actual public human EEG experiment, not synthetic data.

- Participants: S001–S020 (20 of the dataset's 109 volunteers); 60 EDF recordings, runs 4/8/12.
- 900 annotated trials; 822 retained (417 left, 405 right); 78 excluded by fixed epoch-level quality checks.
- Development: S001–S015, 630 trials; leave-one-participant-out cross-validation (15 folds).
- Unseen holdout: S016–S020, 192 trials; no holdout tuning or selection.
- Objective: classify cued left versus right hand motor imagery. **Not general thought reading.**
- Primary metric: arithmetic mean of each participant's balanced accuracy; 50% null reference. Pooled accuracy is reported separately.

## Development comparison

| Model | Mean participant balanced accuracy | Pooled accuracy |
|---|---:|---:|
| Majority / chance reference | 50.00% | 50.63% |
| 3-channel logistic regression | 58.05% | 59.37% |
| 9-channel spectral logistic regression | 53.80% | 55.24% |
| 9-channel CSP + LDA | 60.63% | 61.43% |
| 9-channel neural network (MLP) | 50.63% | 50.95% |

The highest-scoring non-null development candidate was **9-channel CSP + LDA**. The MLP hit its iteration limit in 13/15 development folds; it is not an optimized neural model.

## Final unseen-participant results

| Model | Mean participant balanced accuracy | Pooled accuracy |
|---|---:|---:|
| Majority / chance reference | 50.00% | 51.04% |
| 3-channel logistic regression | 54.64% | 56.77% |
| 9-channel CSP + LDA | 56.72% | 58.85% |

The selected model scored **56.72% average participant balanced accuracy** and **58.85% pooled accuracy** (113/192 correct); the baseline scored 54.64% average participant balanced accuracy. The modest improvement does not establish statistical significance.

| Participant | Usable trials | Balanced accuracy |
|---|---:|---:|
| S016 | 45 | 66.80% |
| S017 | 12 | 50.00% |
| S018 | 45 | 42.29% |
| S019 | 45 | 69.57% |
| S020 | 45 | 54.94% |

Confusion matrix (rows = actual; columns = predicted):

| | Left | Right |
|---|---:|---:|
| Left | 62 | 36 |
| Right | 43 | 51 |

## Protocol

- 160 Hz EEG; epochs 0.5–2.5 seconds after the cue; T1=left, T2=right.
- FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4, measured in µV. Reject nonfinite epochs or peak-to-peak amplitude above 500 µV in any selected channel.
- Original model: 3-channel log mean spectral power (8–13 and 13–30 Hz) plus scaled logistic regression. Extended spectral models use 9 channels, 8–13/13–20/20–30 Hz absolute and relative power, and fixed LR or 2-hidden-layer MLP (32,16).
- CSP: per-epoch 8–30 Hz zero-phase Butterworth filter, normalized covariances, fixed 10% shrinkage, four spatial filters learned only from development training data, log-variance features and shrinkage LDA.
- All estimators and standardizers fit only on the training fold. Select among four non-null models using development mean participant balanced accuracy; fit final selected model and baseline on all development participants and evaluate the fixed holdout.
- Configurations were fixed before evaluating the holdout.

## Reproduce

Python 3.12.16, pinned versions in requirements-benchmark.txt.

    python -m pip install -r requirements-benchmark.txt
    python -m neuroai.benchmark --cache data --output reports/v0.2.0

Downloads approximately 154 MB of public EDF data on the first run; requires no specialized hardware or paid AI API. The output includes results JSON, HTML report, portable CSP + LDA JSON coefficients and a locally trained joblib model. [Published numerical coefficients](model_parameters.json) can be used with neuroai.inference.predict_csp. Do not load untrusted joblib files. Raw EEG and trained binary files are not committed.

The [metrics.json](metrics.json) records all participant counts, scores, library versions and SHA-256 checksums of the 60 source recordings. [report.html](report.html) is an offline HTML report (download and open locally). The benchmark is also available as a manually triggered GitHub Actions workflow.

## Limitations

This fixed 20-participant pilot is not a representative study of all 109 participants; the five-person holdout has wide between-person variation. Rejected trials (notably S017) may reduce real-world coverage. The model is not yet suitable for real-time control or clinical use; there is no claim of statistical significance, hardware/device generalization, reliable free-form thought recognition or medical performance. Future work: more participants, independent dataset validation, calibration across recording sessions and better artifact handling without tuning on this holdout.

Source: [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/); Schalk et al., IEEE TBME 2004 (DOI: 10.1109/TBME.2004.827072); Goldberger et al., Circulation 2000 (DOI: 10.1161/01.CIR.101.23.e215).
