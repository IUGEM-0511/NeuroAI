# v1.9.0 noise-robust activity detection and dynamic threshold optimization

## Reproduce

Python 3.12, CPU Torch and pinned numerical dependencies:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.robust_activity_benchmark --workers 2
python -m neuroai.robust_activity_report
```
Use `--preloaded` if all 18 BNCI 2a MAT files and 100 PhysioNet rest EDF files
S060–109 are already in data/. [BNCI 2014-001](https://bnci-horizon-2020.eu/database/data-sets),
[PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/).
No raw EEG or individual fitted profiles published.

## Frozen protocol

- Nine historical held-person T/E folds. Sources: eight participants' six T runs.
  Target: first T run only. 17 channels, 250 Hz, 1.5 s windows / 0.5 s stride.
  Unlabeled clean first-T-run reference for alignment, robust scaling and shift.
  Trial-grouped two-fold OOF personal heads; pre-cue/imagery reference labels
  used only for training/calibration/scoring, never for E inference.
- Original continuous white-noise T/E conditions exactly v1.8: first T augmentation
  10 µV, later source 5–15 µV seeded (17100+s); E 10 µV (161000+s).
  Extra mixed T (19100+s) and E (19500+s) independent seed streams:
  white SD 5 µV, per-channel 50 Hz sinusoid amplitude 8 µV, random slow
  Gaussian pulses amplitude 25 µV with frontal spatial attenuation,
  35–80 Hz filtered noise with 12 µV peak burst envelope.
  These are stylized simulations, not measured eye blinks, muscle activity or emotions.
- Same four-class active-only Transformer as v1.8 (10 epochs, source clean/white,
  4-window causal context; motor heads and motor mix/temperature trained on
  clean/white T only). All new methods share identical motor scores.
- Each new activity head sees the same clean/white/mixed T groups and rest training.
  Legacy features/head: v1.8 independent causal logistic activity pipeline,
  now with mixed T augmentation. Robust features: common-average referenced
  FFT, estimate median 65–100 Hz flat floor divided by ln(2), cap band
  subtraction at 75%; log relative band/channel power, clean T median/MAD
  normalization. Include aligned tangent diagonal and central-electrode
  covariance terms in 8–13, 13–20, 20–30 Hz and historical relative power;
  current, four completed windows mean and current-minus-mean.
  No explicit trial-relative timing feature. Histories reset on invalid
  windows; OOF restricted to trial-contained windows, E continuous.
- Source-only paired regularization: subsample every third commonly valid
  clean/white and clean/mixed timeline window, unlabeled. Let D be the
  clipped source-standardized perturbed-minus-clean vector. Transform
  standardized input by (I + 4 D^T D / n)^(-1/2) before L2-logistic fit.
  Penalty 0 is matching robust-feature control. Same class balance and
  50/40/10% source/target/rest weighting for all activity heads as v1.8.
  This penalizes log-odds variation along observed synthetic perturbations,
  not all possible noise directions.
- Rest S060–079 train, S080–089 validation (both eye states replayed across two
  OOF fits), S090–109 test (20 people, 40 recordings replayed across 9 models).
  Compute chronological features before subsampling rest train every fourth.
- Three static ablations: legacy, robust unpenalized, robust consistency.
  Dynamic policy on exact same robust consistency scores as static.
  Severity = max across four raw diagnostics of clipped reference-median to
  95th-percentile excess. Activity threshold grows as base + slope * severity,
  capped at .999; never drops as measured severity grows. Idle decision uses
  complementary threshold; class confidence constant. Search activity base
  .50–.99 (11), class confidence .30–.90 (7), dwell 1/2; dynamic includes
  slope 0/.05/.10/.20, static only 0. No E parameter selection or online
  label updates. Maximize worst clean/white/mixed correct-active fraction,
  then mean; enforce worst task idle 5% and rest 0.5% for each condition/eye
  group and supported raw normal/shift subgroups (10+ windows).
  Gross shift, sparse shifted groups, infeasible policies abstain. These are
  calibration budgets, NOT guaranteed E/rest error rates.
- Original v1.6–1.8 aggregate controls copied from v1.8 metrics at commit
  `20bf3961aa612e99764e2f111641a92adede4e79`; validate window counts and hash.
  No historical mixed condition. Matched legacy is a fresh *new* ablation, not
  an exact reproduction of v1.8 (extra training perturbation, different grid).
  No paired historical sample-level significance test, no prospective cohort.
  Rest is not verified moment-to-moment intent; bout counts are contiguous
  per-window class decisions, not commands. No physical control.


## Results

Matched 12,132 original E windows per condition. Quality-valid original/white/mixed:
12,132/12,132/12,132. Historical controls verified by hash and matching counts; not freshly fitted.

| Condition | Head | Pooled activity AUC | Mean-person AUC | Binary BA | Idle positive @ .5 | Active positive @ .5 | Shared motor BA |
|---|---|---|---|---|---|---|---|
| Original | Matched legacy | 0.786 | 0.786 | 70.42% | 23.87% | 64.57% | 50.28% |
| Original | Robust features | 0.774 | 0.785 | 69.55% | 20.01% | 58.57% | 50.28% |
| Original | Robust + consistency | 0.773 | 0.783 | 69.54% | 19.89% | 58.45% | 50.28% |
| White 10 µV | Matched legacy | 0.615 | 0.618 | 58.57% | 46.66% | 63.51% | 36.33% |
| White 10 µV | Robust features | 0.622 | 0.625 | 59.17% | 47.06% | 64.89% | 36.33% |
| White 10 µV | Robust + consistency | 0.624 | 0.628 | 59.38% | 46.42% | 64.63% | 36.33% |
| Mixed simulated artifacts | Matched legacy | 0.676 | 0.679 | 62.04% | 34.53% | 58.19% | 39.76% |
| Mixed simulated artifacts | Robust features | 0.681 | 0.684 | 62.99% | 30.79% | 56.21% | 39.76% |
| Mixed simulated artifacts | Robust + consistency | 0.683 | 0.686 | 62.84% | 30.59% | 55.69% | 39.76% |

| Method | Original BA | 10 µV BA | Mixed BA |
|---|---|---|---|
| v1.6 combined (historical) | 45.91% | 30.46% | — |
| v1.7 fixed (historical) | 45.49% | 30.32% | — |
| v1.7 adaptive (historical) | 45.49% | 30.32% | — |
| v1.8 dual single (historical) | 42.39% | 27.81% | — |
| v1.8 matched dwell (historical) | 42.39% | 27.81% | — |
| v1.8 calibrated dwell (historical) | 42.39% | 27.81% | — |
| v1.9 matched legacy + static | 41.42% | 29.15% | 31.90% |
| v1.9 robust features + static | 40.01% | 29.62% | 31.89% |
| v1.9 consistency + static | 40.00% | 29.73% | 31.78% |
| v1.9 consistency + dynamic | 40.00% | 29.73% | 31.78% |

| Method | Condition | Coverage | Accepted accuracy | Correct / original | Idle as active¹ | Correct active¹ |
|---|---|---|---|---|---|---|
| v1.6 combined (historical) | Original | 32.22% | 56.87% | 18.32% | 6.28% | 14.83% |
| v1.6 combined (historical) | White 10 µV | 9.17% | 34.89% | 3.20% | 4.61% | 3.35% |
| v1.7 fixed (historical) | Original | 63.51% | 49.31% | 31.31% | 25.06% | 30.70% |
| v1.7 fixed (historical) | White 10 µV | 19.01% | 30.36% | 5.77% | 15.19% | 6.23% |
| v1.7 adaptive (historical) | Original | 79.63% | 48.39% | 38.53% | 30.11% | 37.16% |
| v1.7 adaptive (historical) | White 10 µV | 69.17% | 31.15% | 21.55% | 54.34% | 23.14% |
| v1.8 dual single (historical) | Original | 19.38% | 57.46% | 11.14% | 1.31% | 6.18% |
| v1.8 dual single (historical) | White 10 µV | 11.97% | 35.06% | 4.20% | 3.82% | 2.50% |
| v1.8 matched dwell (historical) | Original | 13.53% | 59.66% | 8.07% | 0.24% | 2.31% |
| v1.8 matched dwell (historical) | White 10 µV | 7.73% | 34.86% | 2.70% | 0.52% | 0.60% |
| v1.8 calibrated dwell (historical) | Original | 35.12% | 49.66% | 17.44% | 1.83% | 7.73% |
| v1.8 calibrated dwell (historical) | White 10 µV | 29.37% | 29.69% | 8.72% | 4.10% | 3.03% |
| v1.9 matched legacy + static | Original | 29.66% | 52.67% | 15.62% | 1.83% | 7.53% |
| v1.9 matched legacy + static | White 10 µV | 22.00% | 32.93% | 7.25% | 4.49% | 3.26% |
| v1.9 matched legacy + static | Mixed simulated artifacts | 26.07% | 38.57% | 10.06% | 2.63% | 3.43% |
| v1.9 robust features + static | Original | 21.23% | 51.55% | 10.95% | 0.40% | 2.86% |
| v1.9 robust features + static | White 10 µV | 12.97% | 37.25% | 4.83% | 1.71% | 1.48% |
| v1.9 robust features + static | Mixed simulated artifacts | 18.55% | 39.98% | 7.42% | 0.84% | 1.43% |
| v1.9 consistency + static | Original | 18.60% | 52.53% | 9.77% | 0.48% | 2.78% |
| v1.9 consistency + static | White 10 µV | 10.97% | 38.09% | 4.18% | 1.35% | 1.49% |
| v1.9 consistency + static | Mixed simulated artifacts | 16.54% | 40.56% | 6.71% | 0.91% | 1.33% |
| v1.9 consistency + dynamic | Original | 29.00% | 47.58% | 13.80% | 1.47% | 5.23% |
| v1.9 consistency + dynamic | White 10 µV | 13.11% | 38.72% | 5.08% | 2.11% | 2.06% |
| v1.9 consistency + dynamic | Mixed simulated artifacts | 18.08% | 41.39% | 7.48% | 1.31% | 1.75% |

¹ Denominator is corresponding quality-valid windows. Coverage and correct / original use all original windows. BA = mean-participant balanced accuracy.

| Method | Open active / all (count) | Open bouts | Closed active / all (count) | Closed bouts |
|---|---|---|---|---|
| v1.6 combined (historical) | 0.0417% (9) | — | 0.0927% (20) | — |
| v1.7 fixed (historical) | 0.1205% (26) | — | 0.2131% (46) | — |
| v1.7 adaptive (historical) | 0.5838% (126) | — | 1.0842% (234) | — |
| v1.8 dual single (historical) | 0.0093% (2) | 2 | 0.0046% (1) | 1 |
| v1.8 matched dwell (historical) | 0.0000% (0) | 0 | 0.0000% (0) | 0 |
| v1.8 calibrated dwell (historical) | 0.0371% (8) | 5 | 0.0324% (7) | 5 |
| v1.9 matched legacy + static | 0.0185% (4) | 3 | 0.0185% (4) | 4 |
| v1.9 robust features + static | 0.1900% (41) | 24 | 0.1668% (36) | 20 |
| v1.9 consistency + static | 0.2039% (44) | 27 | 0.1714% (37) | 17 |
| v1.9 consistency + dynamic | 0.1575% (34) | 22 | 0.1158% (25) | 10 |

Calibration summary: {'legacy_static': {'enabled_folds': 9, 'slope_counts': {'0.0': 9}, 'dwell_counts': {'2': 8, '1': 1}, 'max_calibration_idle': 0.041666666666666664, 'max_calibration_rest': 0.004573170731707317, 'mean_calibration_correct_active': [0.10138850318260219, 0.03185840163952536, 0.05126440918003113]}, 'robust_linear_static': {'enabled_folds': 9, 'slope_counts': {'0.0': 9}, 'dwell_counts': {'2': 6, '1': 3}, 'max_calibration_idle': 0.046511627906976744, 'max_calibration_rest': 0.004782146652497344, 'mean_calibration_correct_active': [0.061163157640535606, 0.026045866204701347, 0.0232161095806226]}, 'robust_consistent_static': {'enabled_folds': 9, 'slope_counts': {'0.0': 9}, 'dwell_counts': {'2': 6, '1': 3}, 'max_calibration_idle': 0.044444444444444446, 'max_calibration_rest': 0.004868549172346641, 'mean_calibration_correct_active': [0.06034873338293302, 0.026951362365742346, 0.024432807311025286]}, 'robust_dynamic': {'enabled_folds': 9, 'slope_counts': {'0.1': 1, '0.05': 1, '0.2': 4, '0.0': 3}, 'dwell_counts': {'2': 7, '1': 2}, 'max_calibration_idle': 0.044444444444444446, 'max_calibration_rest': 0.0048721071863581, 'mean_calibration_correct_active': [0.12931578773554117, 0.029987185073696205, 0.028075794560569918]}}. Full CPU benchmark 399.3 seconds. Static consistency and dynamic share exactly the same forced scores. Calibration limits do not guarantee E risk. Historical methods unavailable for mixed.

**10 µV:** legacy 4.49%/3.26%, robust features 1.71%/1.48%, consistency static 1.35%/1.49%, consistency dynamic 2.11%/2.06% (idle-as-active / correct-active).
**Mixed:** legacy 2.63%/3.43%, robust features 0.84%/1.43%, consistency static 0.91%/1.33%, consistency dynamic 1.31%/1.75%. No E-dependent retuning.

## Interpretation

The robust consistency head improves pooled white-noise activity AUC from
0.591 (historical v1.8) to 0.624, versus 0.615 for the freshly fitted legacy
head with the same extra augmentation. Forced five-state white-noise BA
improves from 27.81% to 29.73%, still below v1.6 (30.46%); original-signal BA
drops from 42.39% to 40.00%. The consistency penalty adds only a small
increment over robust features alone. Dynamic policy raises correct-active
recall versus matched consistency-static (white 1.49% to 2.06%, mixed 1.33%
to 1.75%) but also raises task-idle false activity (white 1.35% to 2.11%,
mixed 0.91% to 1.31%). External-rest false activity decreases relative to
consistency-static yet increases relative to v1.8 calibrated dwell. The fresh
legacy ablation preserves more correct active windows and has lower held-out
rest false activity than the robust variants; its task-idle false activity
is higher. None is a decisive across-condition winner or ready for control.
Retain all variants and historical baselines; do not choose on E results.
