# v1.5.0 noise-aware training and joint background rejection

## Reproduce

Python 3.12, pinned numerical packages and CPU Torch (for the existing shared
benchmark imports):
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.noise_aware_benchmark
python -m neuroai.noise_aware_report
```

Use `--preloaded` with all 18 T/E files under `data/bnci2a`, and all
R01/R02 EDF records S060–S109 under `data/rest`. Sources:
[BNCI Horizon database](https://bnci-horizon-2020.eu/database/data-sets),
2014-001, and [PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/).
Individual datasets are not redistributed under our MIT license.

## Fixed protocol

- Nine historical held-person-out T/E folds, 17 channels, 250 Hz,
  1.5-second window, 0.5-second stride. Matched 12,132 original valid labeled
  E windows. The target first T task run supplies only the alignment and raw
  signal reference plus its labeled calibration windows.
- Clean-trained reference: v1.3 direct class-balanced weighted raw descriptor
  classifier (source-only scaling, 25% target supervision).
- New classifier: one additional synthetic white-noise copy per quality-valid
  labeled source and target T window, each copy with random SD uniformly from
  3 to 18 µV. Newly invalid perturbed windows excluded. Preserve original row
  index for target trial-grouped calibration separation. Same model architecture,
  no label or E features in noise generation. This is augmentation, not
  denoising or a new measurement of environmental artifacts.
- Two-stage activity/background proxy: source task active versus task idle and
  optional external rest. Active receives half of source weight; remaining
  half is split equally between task idle and external rest if included. Target
  task-only supervision gets 25% of total weight. Source MI-only feature
  standardization. Rest projected using the target calibration reference.
- External rest groups: S060–S079 train, S080–S089 validate, S090–S109 test;
  both eyes-open and eyes-closed recordings. Downsample training/validation
  windows by selecting every fourth 0.5-second window. No test group recording
  enters fitting or threshold selection, and test used at full window stride.
  The three groups are distinct within this experiment; datasets were used
  historically in NeuroAI, so not an independent prospective cohort.
- Two target calibration folds with no overlapping trial IDs: use matched
  original and augmented training rows for each split. Fit temperature and
  confidence threshold using OOF target clean predictions. Choose each task-only
  / rest-aware activity cutoff using calibration OOF active and idle predictions
  and validation rest scores; prefer low mean idle/rest acceptance with at least
  40% calibration active recall if feasible. Refit on full target first run,
  so confidence and threshold calibration after refit are approximate.
- E evaluation: clean, and fixed random Gaussian white-noise SD 5/10/15 µV
  (new predeclared seed, not identical noise realization as v1.4). Re-screen
  after noise injection; report original and valid counts. Compare both forced
  classifiers on identical quality-valid windows. Test four policies:
  confidence only, confidence+signal guard, confidence+guard+MI-only activity
  gate, confidence+guard+rest-aware activity gate. Active predictions require
  the activity score to pass; idle predictions only require signal/confidence.
  Report coverage and correct-and-accepted fractions over all original
  windows, conditional accepted accuracy, and idle-as-active/correct-active
  fractions among corresponding quality-valid labeled windows.
- External resting test: same fitted models and thresholds, no refit or threshold
  change. Report active-state classifications among all model-windows, no
  claim about actual intention or virtual-command event rate.

## Results

The clean reference reproduces the historical v1.3 direct weighted baseline (40.83%). Compare matched v1.5 runs rather than v1.4 noise results with different seeds.

| Synthetic noise SD | Quality-valid / original | Clean-trained BA | Noise-augmented BA | Change |
|---|---:|---:|---:|---:|
| 0 µV | 12,132/12,132 | 40.83% | 43.16% | +2.33 pp |
| 5 µV | 12,132/12,132 | 23.78% | 32.73% | +8.95 pp |
| 10 µV | 12,132/12,132 | 21.88% | 28.44% | +6.56 pp |
| 15 µV | 12,132/12,132 | 21.10% | 26.51% | +5.41 pp |

| Added noise | Policy | Coverage | Accepted accuracy | Correct / original | Idle classified as active¹ | Correct active¹ |
|---|---|---:|---:|---:|---:|---:|
| 0 µV | Confidence only | 77.84% | 46.99% | 36.57% | 40.14% | 36.27% |
| 0 µV | Confidence + raw signal guard | 57.38% | 49.98% | 28.68% | 25.34% | 27.66% |
| 0 µV | Confidence + guard + task-only activity | 38.40% | 49.45% | 18.99% | 9.55% | 15.44% |
| 0 µV | Confidence + guard + rest-aware activity | 31.40% | 52.23% | 16.40% | 6.28% | 12.18% |
| 5 µV | Confidence only | 73.77% | 34.59% | 25.52% | 48.29% | 25.53% |
| 5 µV | Confidence + raw signal guard | 41.23% | 36.27% | 14.95% | 26.53% | 14.98% |
| 5 µV | Confidence + guard + task-only activity | 27.73% | 35.91% | 9.96% | 12.29% | 8.68% |
| 5 µV | Confidence + guard + rest-aware activity | 21.21% | 37.12% | 7.87% | 7.68% | 6.05% |
| 10 µV | Confidence only | 68.86% | 29.42% | 20.26% | 52.59% | 21.10% |
| 10 µV | Confidence + raw signal guard | 15.41% | 30.55% | 4.71% | 11.73% | 4.78% |
| 10 µV | Confidence + guard + task-only activity | 10.66% | 30.39% | 3.24% | 6.72% | 2.93% |
| 10 µV | Confidence + guard + rest-aware activity | 7.53% | 30.74% | 2.32% | 3.94% | 1.77% |
| 15 µV | Confidence only | 67.46% | 27.44% | 18.51% | 51.87% | 19.28% |
| 15 µV | Confidence + raw signal guard | 9.55% | 28.67% | 2.74% | 7.32% | 2.85% |
| 15 µV | Confidence + guard + task-only activity | 7.12% | 28.70% | 2.04% | 4.81% | 1.98% |
| 15 µV | Confidence + guard + rest-aware activity | 4.54% | 28.49% | 1.29% | 2.59% | 1.03% |

¹ Among corresponding quality-valid labeled idle or active windows. Coverage and correct / original are calculated over all original task windows. Accepted accuracy is conditional on acceptance.

| Test rest state | Clean forced active / all | Augmented forced active / all | Confidence-only active / all | + Guard active / all | + Task-only activity active / all | + Rest-aware activity active / all |
|---|---:|---:|---:|---:|---:|---:|
| eyes open | 74.97% | 63.03% | 51.86% | 7.85% | 4.57% | 0.0046% |
| eyes closed | 83.74% | 75.97% | 62.85% | 7.72% | 5.43% | 0.0371% |

External-rest rates describe window-level active classifications, not actual motor intention or command triggers. Each recording is evaluated by nine models, not nine independent observations.

## Limits

Synthetic white noise is not a measured real-world noise, muscle artifact,
or emotion condition. Rest labeled as background is a task proxy; hardware,
dataset, and montage differences may account for discrimination. Rest has no
moment-to-moment motor-intent labels. Overlapping windows are correlated.
No independent prospective new cohort, physical headset, or actual trigger
validation. Acceptance is not a guarantee; prior conservative virtual-command
path is unchanged. No raw EEG, individual traces or participant models
are redistributed.

[Aggregate metrics](metrics.json) · [Offline report](report.html)
