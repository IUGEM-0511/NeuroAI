# v1.7.0 causal temporal Transformer + personalized adaptive abstention

## Reproduce

Python 3.12, pinned numerical packages and CPU Torch:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.temporal_benchmark --workers 3
python -m neuroai.temporal_report
```

Add `--preloaded` with 18 BNCI 2a MAT files and 100 R01/R02 EDF recordings
S060–S109. Sources: [BNCI 2014-001](https://bnci-horizon-2020.eu/database/data-sets)
and [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/).

## Frozen protocol

Nine historical held-person-out T/E folds; other eight subjects' six T runs
and target first T run only. Same 17 channels, 250 Hz, 1.5 s completed
windows, 0.5 s stride, T first-run unlabeled feature alignment and raw
signal guard as v1.6. All E windows processed chronologically, including
unlabeled windows. Match original quality-valid labeled E windows after
re-screening. Continuous 10 µV white noise generated with the SAME E seed
160000 + 100*noise_level + target_subject as v1.6; no label-guided noise.
New methods have identical E samples and quality masks.

**Frozen control:** v1.6 combined from the already published
`benchmarks/v1.6.0/metrics.json` at commit
`b5638a45252159ab1e4514731f645280343ed9a4`. Verify actual E original/valid and
rest model-window counts; record SHA-256 in new JSON. The control is a
historical matched-protocol aggregate, **not retrained in v1.7**. No
per-window paired significance analysis against the saved aggregate.
V1.7 uses continuous-noise T augmentation (first run 10 µV, subsequent
runs seeded 5–15 µV) instead of independent-window augmentation, so the
comparison changes training and architecture, not a one-factor ablation.

**New candidates:**
- Source causal Transformer: prior three plus current completed windows.
  48-wide, two layers, four attention heads, explicit presence bit,
  causal attention mask, deterministic initialization, no dropout,
  10 fixed source epochs, class-balanced loss. Train exclusively on
  source T clean/continuous-noise copies. Standardize from source labeled
  rows only. Unknown windows may be input history; no labels used for
  inference. Invalid windows and recording boundaries reset history.
- Pooled temporal: freeze source Transformer, concatenate latent and
  current-window relative spectral power descriptors; fit 75/25 weighted
  source/target head.
- Personalized: blend pooled head and separately fitted target-only
  head; weight 0, .25, .5, .75, 1 chosen by two T trial-grouped OOF folds
  from both clean and synthetic-noise calibration windows. The two
  variants share identical forced class predictions.
- Fixed rejection: T OOF temperatures (clean + noisy), per-candidate
  confidence/activity thresholds on clean T OOF and separate rest
  validation, same calibrated raw guard as v1.6. Common rest-aware
  background score from source/target raw aligned descriptors.
- Adaptive rejection: same personalized scores, temperatures and
  activity estimator. Split by reference-range vs shifted diagnostics.
  A gross shift (any diagnostic exceeds T upper limit by log(4)) always
  abstains. For each other stratum, select confidence/activity thresholds
  on both clean and synthetic-noise T OOF plus validation-rest scores,
  maximizing correct active acceptance subject to calibration idle-active
  <=10% and validation rest-active <=2% if feasible; otherwise minimize
  excess. If fewer than 10 idle/active/rest records or any of five T labels
  missing, disable that stratum entirely. These numerical bounds are
  heuristics, not clinical safety guarantees.
- T calibration context only inside full held-out trials, reset at gaps;
  E and external rest never use cue-based resets. Calibration refit and
  train/E context mismatch may shift operating characteristics.

Rest: S060–079 train (20 people, subsampled every fourth window), S080–089
validation (10 people, full stride), S090–109 test (20 people, 40 recordings,
full stride). Validation rest scored with each OOF head; test rest scored
with each final fold. All models (including frozen control) use the same
test people. No verified moment-to-moment intention labels.

## Results

Matched 12,132 original E windows; valid clean/noisy: 12,132/12,132. BA means mean participant balanced accuracy. Frozen v1.6 control hash verified and counts match; control not freshly refit. Personalized policies have exactly the same forced classifier.

| Method | Clean BA | 10 µV BA |
|---|---:|---:|
| v1.6 combined (frozen historical control) | 45.91% | 30.46% |
| Source causal Transformer | 40.75% | 27.34% |
| Pooled temporal transfer | 43.60% | 29.09% |
| Personalized Transformer + fixed rejection | 45.49% | 30.32% |
| Personalized Transformer + adaptive rejection | 45.49% | 30.32% |

| Method | Noise | Coverage | Accepted accuracy | Correct / original | Idle as active¹ | Correct active¹ |
|---|---|---:|---:|---:|---:|---:|
| v1.6 combined (frozen historical control) | 0 µV | 32.22% | 56.87% | 18.32% | 6.28% | 14.83% |
| v1.6 combined (frozen historical control) | 10 µV | 9.17% | 34.89% | 3.20% | 4.61% | 3.35% |
| Source causal Transformer | 0 µV | 69.11% | 43.49% | 30.06% | 19.69% | 25.54% |
| Source causal Transformer | 10 µV | 23.39% | 25.37% | 5.93% | 12.77% | 4.59% |
| Pooled temporal transfer | 0 µV | 65.97% | 46.82% | 30.89% | 21.48% | 27.95% |
| Pooled temporal transfer | 10 µV | 18.90% | 29.18% | 5.51% | 14.44% | 5.68% |
| Personalized Transformer + fixed rejection | 0 µV | 63.51% | 49.31% | 31.31% | 25.06% | 30.70% |
| Personalized Transformer + fixed rejection | 10 µV | 19.01% | 30.36% | 5.77% | 15.19% | 6.23% |
| Personalized Transformer + adaptive rejection | 0 µV | 79.63% | 48.39% | 38.53% | 30.11% | 37.16% |
| Personalized Transformer + adaptive rejection | 10 µV | 69.17% | 31.15% | 21.55% | 54.34% | 23.14% |

¹ Among corresponding quality-valid labeled idle or active windows. Coverage and correct / original are per all original valid windows; accepted accuracy is conditional.

| Method | Open active / all (count) | Closed active / all (count) | Open coverage | Closed coverage |
|---|---:|---:|---:|---:|
| v1.6 combined (frozen historical control) | 0.0417% (9) | 0.0927% (20) | 4.26% | 2.18% |
| Source causal Transformer | 0.3197% (69) | 0.2270% (49) | 7.74% | 5.82% |
| Pooled temporal transfer | 0.1205% (26) | 0.1992% (43) | 4.71% | 3.19% |
| Personalized Transformer + fixed rejection | 0.1205% (26) | 0.2131% (46) | 3.25% | 2.16% |
| Personalized Transformer + adaptive rejection | 0.5838% (126) | 1.0842% (234) | 13.37% | 13.28% |

Rest active rates are classification proxies, not verified intention or command events.

Personal mixture fold counts: {'1.0': 3, '0.75': 3, '0.5': 2, '0.25': 1}; normal/shift enabled folds: {'0': 9, '1': 7}. Mean target clean/noisy labeled calibration windows: {'calibration_clean': 224.77777777777777, 'calibration_noisy': 224.77777777777777}. Labeled E stratum counts: clean {'-1': 0, '0': 9277, '1': 2855}; 10 µV {'-1': 0, '0': 3165, '1': 8967} (-1 gross, 0 reference, 1 shifted). Mean fit wall time 42.3 s; full benchmark 233.1 s; 83,268 valid full-stream scoring passes at 1.623 ms per window (shared features and new candidates; not end-to-end latency).


**Decision:** keep v1.6 combined as the conservative historical reference; v1.7 adaptive rejection is experimental, not a default command policy. The personalized Transformer nearly matches but does not exceed v1.6 forced BA. At 10 µV, adapting rejection raises correctly accepted active-window fraction from 6.23% to 23.14% versus the same fixed personalized model, but idle-as-active rises from 15.19% to 54.34%. On clean E, idle-as-active is 30.11%. The calibration idle target does not generalize to E; open/closed resting activity classification also increases to 0.5838%/1.0842%. This is an availability/selectivity tradeoff, not established practical safety or a net accuracy gain. No E-dependent retuning performed.

## Limits

Historical reused data; continuous added white noise does not establish
resilience to real motion, emotion, electromagnetic artifacts or implants.
Cross-dataset rest discrimination may reflect differences in hardware,
montage and acquisition. Correlated overlapping windows, only nine
task subjects, no independent prospective cohort. Thresholds learned from
T validation are not guaranteed on E. Low resting active rate is not
a real command-trigger rate. The current model sees up to 3 seconds of
sample history but end-to-end response latency is unverified. No new
physical headset or clinical validation. Existing conservative virtual
command policy unchanged. No raw EEG or subject profiles redistributed.

[Aggregate metrics](metrics.json) · [Offline report](report.html)
