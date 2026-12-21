# v1.8.0 independent activity proxy + dual-stage temporal decoding

## Reproduce

Python 3.12, pinned numerical dependencies and CPU Torch:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.dual_stage_benchmark --workers 3
python -m neuroai.dual_stage_report
```

Add `--preloaded` with 18 BNCI 2a MAT files and 100 R01/R02 EDF recordings
S060–S109. [BNCI 2014-001](https://bnci-horizon-2020.eu/database/data-sets),
[PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/).
No raw EEG or individual profiles redistributed.

## Frozen experimental protocol

Same nine historical held-person-out T/E folds as v1.7: other eight people's
six T runs, target first T run only; 17 channels, 250 Hz, 1.5 s completed
windows at 0.5 s stride, first-run unlabeled alignment and raw shift guard.
Exactly v1.7 data preparation and continuous-noise training augmentation
(first T run 10 µV, later source runs seeded 5–15 µV). E conditions 0 and
10 µV continuous white noise, same seeds 160000 + 100*noise_level + subject,
original quality-valid labeled reference windows and re-screening. All
valid E windows (including unlabeled) processed sequentially, no cue access.

Historical controls copied from v1.7 metrics at commit
`55aa90e7371c6f34cc86a49b4ef6bf3e868173fb`, including frozen v1.6 combined
and v1.7 personal fixed/adaptive; verify original/valid E window and rest
model-window counts and store hash. No refit, no paired sample-level test
against controls; changed architecture/training objective and thresholds.

Independent activity stage:
- Current aligned descriptor plus spectral mean of up to four completed
  windows and current-minus-mean power feature. Resets at invalid windows
  or recording boundary. Labels 0 versus active 1–4; unknown remains unlabeled.
- Independent class-balanced task logistic regression (source 50% weight,
  target 40%; 10% rest training background negatives). Source-only scaler.
  Unlike v1.7, activity is the first stage and not gated by five-class
  confidence. Rest training features computed at full stride THEN
  subsampled every fourth valid row.
- Activity score threshold 0.5 for forced classification, with separate
  ROC-AUC and mean person balanced accuracy metrics.

Active motor stage:
- Source-only causal Transformer, 4 completed windows, two layers,
  four attention heads, 48-wide, same classifier architecture as v1.7
  except four logit classes. Source scaler and loss restricted to four
  active labels; unlabeled/idle history available, no future.
- Frozen latent plus residual spectral feature, pooled 75/25 and target-
  only four-class linear heads; choose blend and temperature on two
  trial-grouped T OOF folds, clean and 10 µV target augmentation.
- Forced classification: idle if activity score <0.5, otherwise motor
  argmax. Independent motor BA computed among reference active windows.

Policy variants share exactly the same classifier. Stage one activity and
stage two motor confidence independently required for active classification.
Idle accepted only below complementary activity threshold. Raw reference
shift increases or leaves thresholds unchanged; gross shift abstains.
Disable shifted acceptance when fewer than 10 idle, active, or rest
calibration examples in shifted subgroup. Calibrate thresholds on T OOF
and separate validation rest, constrain **worst** clean/noisy idle group
<=5%, worst eyes-open/closed rest group <=0.5%, and sufficient reference/shift
subgroups (at least ten examples). Optimize minimum clean/noisy correct
active fraction, then mean, then lower false activity; if no feasible
candidate, disable. Budgets apply to calibration, not guaranteed on E.
Grid: activity .50–.99 (11 values), class confidence .30–.90 (7 values),
shift margins 0/.05/.10. Evaluate:

1. **Dual single:** choose thresholds with dwell=1.
2. **Matched dwell:** same thresholds, require two consecutive same-class
   active candidates, so any effect is due to confirmation only.
3. **Calibrated dwell:** select thresholds and dwell 2 or 3 jointly on T.
   A rejection, idle, invalid window or class change resets confirmation.
   Recording boundaries reset. Returns window decisions, not commands.
   Confirmation may introduce latency, no measured device latency.

Rest S060–079 train, S080–089 validation (both eye states replayed against
both OOF head fits), S090–109 test (20 people/40 recordings), full test
cadence. External rest states lack verified moment-to-moment intention.
T OOF histories restricted to complete trial windows and disjoint trials;
E histories do not reset on cues. This and final refit introduce mismatch.

## Results

Matched 12,132 original E windows; valid clean/noisy: 12,132/12,132. Historical control hash/counts match; controls not freshly refit. BA is mean participant balanced accuracy. New policies share identical forced classification.

| Noise | Activity AUC (pooled) | Activity BA | Activity idle positive at 0.5 | Activity active positive at 0.5 | Motor BA on labeled active |
|---|---:|---:|---:|---:|---:|
| 0 µV | 0.791 | 71.27% | 24.03% | 66.33% | 50.28% |
| 10 µV | 0.591 | 56.27% | 47.89% | 59.99% | 36.33% |

| Method | Clean BA | 10 µV BA |
|---|---:|---:|
| v1.6 combined (historical) | 45.91% | 30.46% |
| v1.7 personalized fixed (historical) | 45.49% | 30.32% |
| v1.7 personalized adaptive (historical) | 45.49% | 30.32% |
| v1.8 dual single | 42.39% | 27.81% |
| v1.8 matched 2-window confirmation | 42.39% | 27.81% |
| v1.8 calibrated confirmation | 42.39% | 27.81% |

| Method | Noise | Coverage | Accepted accuracy | Correct / original | Idle as active¹ | Correct active¹ |
|---|---|---:|---:|---:|---:|---:|
| v1.6 combined (historical) | 0 µV | 32.22% | 56.87% | 18.32% | 6.28% | 14.83% |
| v1.6 combined (historical) | 10 µV | 9.17% | 34.89% | 3.20% | 4.61% | 3.35% |
| v1.7 personalized fixed (historical) | 0 µV | 63.51% | 49.31% | 31.31% | 25.06% | 30.70% |
| v1.7 personalized fixed (historical) | 10 µV | 19.01% | 30.36% | 5.77% | 15.19% | 6.23% |
| v1.7 personalized adaptive (historical) | 0 µV | 79.63% | 48.39% | 38.53% | 30.11% | 37.16% |
| v1.7 personalized adaptive (historical) | 10 µV | 69.17% | 31.15% | 21.55% | 54.34% | 23.14% |
| v1.8 dual single | 0 µV | 19.38% | 57.46% | 11.14% | 1.31% | 6.18% |
| v1.8 dual single | 10 µV | 11.97% | 35.06% | 4.20% | 3.82% | 2.50% |
| v1.8 matched 2-window confirmation | 0 µV | 13.53% | 59.66% | 8.07% | 0.24% | 2.31% |
| v1.8 matched 2-window confirmation | 10 µV | 7.73% | 34.86% | 2.70% | 0.52% | 0.60% |
| v1.8 calibrated confirmation | 0 µV | 35.12% | 49.66% | 17.44% | 1.83% | 7.73% |
| v1.8 calibrated confirmation | 10 µV | 29.37% | 29.69% | 8.72% | 4.10% | 3.03% |

¹ Among corresponding quality-valid labeled task windows; coverage and correct/original per all original windows. Accepted accuracy is conditional.

| Method | Open active / all (count) | Closed active / all (count) | Open bouts | Closed bouts |
|---|---:|---:|---:|---:|
| v1.6 combined (historical) | 0.0417% (9) | 0.0927% (20) | — | — |
| v1.7 personalized fixed (historical) | 0.1205% (26) | 0.2131% (46) | — | — |
| v1.7 personalized adaptive (historical) | 0.5838% (126) | 1.0842% (234) | — | — |
| v1.8 dual single | 0.0093% (2) | 0.0046% (1) | 2 | 1 |
| v1.8 matched 2-window confirmation | 0.0000% (0) | 0.0000% (0) | 0 | 0 |
| v1.8 calibrated confirmation | 0.0371% (8) | 0.0324% (7) | 5 | 5 |

Bouts are positive same-class runs, NOT command events; historical controls lack bout counts.

**10 µV findings:** v1.7 adaptive idle-as-active 54.34%, correct-active 23.14%; v1.8 single 3.82%/2.50%, matched dwell 0.52%/0.60%, calibrated dwell 4.10%/3.03% (idle-as-active / correct-active). Conservative calibration constraints are not E guarantees; examine both error and rejected activity before considering use. No test-dependent retuning.

Personal weights: {'0.75': 4, '1.0': 2, '0.5': 3}. Policy summary (calibration only): {'dual_single': {'enabled_folds': 9, 'shift_enabled_folds': 7, 'dwell_counts': {'1': 9}, 'mean_activity': 0.8955555555555557, 'mean_class_conf': 0.4222222222222222, 'mean_shift_margin': 0.011111111111111112, 'maximum_calibration_worst_idle': 0.046511627906976744, 'maximum_calibration_worst_rest': 0.004807692307692308, 'mean_calibration_correct_active': [0.08868019272016313, 0.01992710014054136]}, 'dual_calibrated_dwell': {'enabled_folds': 9, 'shift_enabled_folds': 7, 'dwell_counts': {'2': 6, '3': 3}, 'mean_activity': 0.7055555555555555, 'mean_class_conf': 0.3, 'mean_shift_margin': 0.01666666666666667, 'maximum_calibration_worst_idle': 0.021739130434782608, 'maximum_calibration_worst_rest': 0.004807692307692308, 'mean_calibration_correct_active': [0.11584093867813, 0.028272055532830926]}}. Mean fit wall time 39.6 s; total benchmark 229.5 s; 83,268 valid full-stream passes at 1.642 ms/window (shared scoring; not device latency).


## Limitations

Historical reused datasets, nine task subjects, correlated overlapping
windows, synthetic noise not measured motion, mental-state or environmental
artifact. Idle/active are cued task proxies, not verified intent or thoughts.
Rest discrimination may use different hardware, montage and recording
conditions. Active bouts are contiguous accepted positive same-class
window runs, not command events or false commands per minute. Thresholds
may not generalize across sessions. No prospective cohort, actual headset,
physical action, end-to-end latency or clinical validation. Existing
virtual-command pipeline is unchanged. No E-dependent parameter tuning.

[Aggregate metrics](metrics.json) · [Offline report](report.html)
