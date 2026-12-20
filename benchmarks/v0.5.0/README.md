# NeuroAI v0.5.0 — Personalized calibration and recorded EEG replay

## Cross-session design

The [BNCI 2014-001 / BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf) dataset has 9 participants, 2 sessions, and 2,592 annotated hand imagery trials. Fixed v0.4 preprocessing is reused: 17 common electrodes, cue+0.5–3.5 s, 4–35 Hz, resampled from 250 Hz to 80 Hz, average reference and per-epoch RMS normalization. Artifact flags and fixed signal quality screens retain 1,163 Session T and 1,183 Session E trials. Both sessions were previously scored zero-shot in v0.4; this is **retrospective cross-session evaluation**, not a never-before-evaluated cohort.

The PhysioNet-trained v0.4 FBC-inspired transfer model is frozen. For each participant independently, candidate models use only T-session features and labels, selecting via out-of-fold mean balanced accuracy (3-fold held-run groups where feasible; stratified trial-level fallback when limited budget spans too few runs). Final candidate is refit using only that participant's selected calibration data. The four fixed budgets (8, 16, 32 first retained trials per class chronologically, or all retained trials) are evaluated independently; the full-budget result is reported as the primary calibrated endpoint. No E-session signal or label is used during model fitting or candidate selection. All profiles are saved before loading E.

Candidates: frozen network, logistic regression on frozen neural features, shrinkage covariance CSP with logistic regression, arithmetic-reference whitened log-covariance tangent features with logistic regression, and equal-weight hybrid. Covariance features use four fixed bands (8–30, 8–13, 13–20, 20–30 Hz); SPD regularization is 5%, all fitted statistics are derived from calibration data. This is an inspired covariance tangent implementation, not an exact paper replication or a geometric-mean Riemannian method. Exact hyperparameters appear in code. Tie-breaking favors the fixed candidate order starting with frozen. The 9-person cohort is too small for strong confirmatory conclusions.

## Results

| Calibration budget per participant | Total T labels | E mean participant BA | E pooled accuracy |
|---|---:|---:|---:|
| None (v0.4) | 0 | 72.85% | 73.12% |
| 8 per class | 144 | 70.01% | 69.99% |
| 16 per class | 288 | 76.62% | 76.58% |
| 32 per class | 576 | 75.86% | 75.82% |
| full | 1,163 | 80.34% | 80.39% |

Matched full-calibration gain: **+7.49 percentage points**, paired descriptive participant bootstrap 95% interval [+0.28, +14.59] pp (10,000 resamples, seed 42; not a confirmatory significance test). The smallest sample budget was worse than zero-shot; intermediate budgets are not monotonically better. All budgets were fixed before the evaluation. Candidate-level E diagnostic scores are reported but were not used for selection. Model JSON reload matched predicted probabilities across 4,732 budget-trial predictions. The personalized profiles are regenerated locally rather than redistributed.

### Selective prediction, full calibration

| Score threshold | Accepted | Coverage of 1,183 | Accepted pooled accuracy |
|---|---:|---:|---:|
| 60% | 893 | 75.49% | 88.02% |
| 70% | 625 | 52.83% | 93.76% |
| 80% | 414 | 35.00% | 97.58% |
| 90% | 225 | 19.02% | 98.22% |

The gate abstains on low-score trials. Accepted accuracy is conditional and not overall accuracy; probabilities are **not calibrated confidence guarantees**. Thresholds were fixed before scoring, not selected to meet a target.

## Rolling-window replay

The simulated receiver feeds the E session samples in chronological order and uses a 750-sample rolling buffer (3 seconds at 250 Hz). Windows end 5.0, 5.5 and 6.0 s after trial onset (cue begins at 2 s); zero-phase filters see only the completed trailing window. Offline known hand-trial cues and artifact annotations gate outputs. No future sample participates and no actual class label drives the prediction. The 5.5 s canonical window agrees with batch evaluation (confusion matrix and trial count).

| End time from trial onset | Valid windows | Rejected windows | Mean participant BA |
|---|---:|---:|---:|
| 5.0 s | 1,183 | 113 | 79.20% |
| 5.5 s | 1,183 | 113 | 80.34% |
| 6.0 s | 1,183 | 113 | 77.13% |

Local single-window computation (20 measured windows): median 10.54 ms, p95 15.42 ms. This excludes the 3-second acquisition interval, disk read, hardware, display and transport. The dashboard is an offline playback of precomputed outputs, not on-device inference in the browser; it has play/pause, seek, playback speed and an adjustable abstention gate. This does **not** evaluate idle-state false positives, spontaneous intentions, continuous uncontrolled operation, or implanted/live BCI.

## Reproduce, no paid API

Python 3.12 is recommended:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-eegnet.txt
python -m neuroai.calibration_benchmark --cache data --output reports/v0.5.0
python -m neuroai.replay --cache data --output reports/v0.5.0 --subject 1
python -m neuroai.aggregate_release --input reports/v0.5.0 --output reports/v0.5.0/public
python -m unittest discover -s tests -v
```

The first run downloads approximately 744 MiB of public MAT files; the existing v0.4 transfer weights are used directly. Open `reports/v0.5.0/replay_dashboard.html` with a local web browser. Use `--subject 1..9` for another recorded participant. The generated dashboard contains a decimated signal trace and is intentionally kept local; raw EEG and participant-fitted models are not committed. Only group-level aggregate metrics and the aggregate report are public; detailed participant metrics, recording identities/hashes, personal profiles and signal traces remain local. The manual Actions workflow reproduces them. Package/hardware differences may affect timings and small numerical details.

References: [Barachant et al., covariance geometry for BCI](https://doi.org/10.1109/TBME.2011.2172210), [BCI Competition IV review](https://doi.org/10.3389/fnins.2012.00055), [FBCNet](https://arxiv.org/abs/2104.01233). This system classifies cued motor imagery and is neither a general thought reader nor a medical device.
