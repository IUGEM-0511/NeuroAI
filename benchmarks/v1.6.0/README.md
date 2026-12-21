# v1.6.0 algorithm lab: matched ablation and combination

## Reproduction

Python 3.12, pinned numerical packages and CPU Torch (for shared historical
benchmark imports):
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.algorithm_benchmark --workers 3
python -m neuroai.algorithm_report
```

Use `--preloaded` with the 18 BNCI 2a files and 100 R01/R02 rest recordings
S060–S109. Data sources:
[BNCI 2014-001](https://bnci-horizon-2020.eu/database/data-sets) and
[PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/).

## Method background

- [Barachant et al., Multiclass brain-computer interface classification by Riemannian geometry (2012)](https://doi.org/10.1109/TBME.2011.2172210) motivates covariance geometry classifiers.
- [Arsigny et al., Log-Euclidean metrics (2006)](https://doi.org/10.1002/mrm.20965) motivates the matrix-log distance.
- [Vincent et al., Extracting and Composing Robust Features with Denoising Autoencoders (2008)](https://www.cs.utoronto.ca/~larocheh/publications/icml-2008-denoising-autoencoders.pdf) motivates corruption/reconstruction. Our linear reduced-rank method is not their neural architecture.

## Frozen comparison

All methods use identical historical nine held-person T/E folds. Source:
six T task runs from the other eight participants. Target: only first T run,
including its unlabeled quality-valid reference and labeled calibration
windows. First-run reference alignment independently estimated for raw and
filtered descriptors. 17 common channels, 250 Hz, 1.5 s windows and 0.5 s stride.
All supervised methods train on clean plus one randomized 3–18 µV white-noise
copy per valid labeled T window (v1.5 augmentation), class-balanced weights,
target receives 25% weight except the personal-only branch.

- **Baseline:** same raw aligned covariance tangent + spectral linear
  weighted classifier as the v1.5 noise-augmented method.
- **Temporal:** baseline causal EMA, fixed current weight 0.65; reset on
  invalid samples or recording boundary. Across unknown-label windows use
  scores, not labels or cues; no future windows. No HMM or learned recurrent
  model in this version.
- **Self-supervised:** source-only paired clean/noisy alignment descriptors,
  64-dimensional clean PCA target, random 25% masking of both clean and
  noisy inputs, ridge regression (alpha 10) predicts clean latent. No
  labels in this stage. Concatenate predicted latent to original
  standardized descriptor, then fit same supervised transfer classifier.
  Lightweight linear self-supervision, not a full deep EEG pretraining model.
- **Riemannian:** log-Euclidean MDM on the five-band symmetric log coordinates.
  Source and target class means weighted 75/25, distances divided by source
  within-class band dispersion. This compares a different geometry-only
  classifier to the existing geometry-plus-power linear baseline.
- **Personalized:** independently fit personal-only linear model using
  source scaling; choose mixture weight from 0, .25, .5, .75 based on mean
  class-balanced accuracy of two target T trial-disjoint OOF folds.
- **Adaptive filter:** per-window per-channel 45–100 Hz median noise power
  estimate, bounded spectral subtraction (20% residual power floor, unity
  upper gain); original window is used if filtering violates quality.
  Train and test the same weighted linear classifier with filtered EEG.
- **Combined:** equal score blend of self-supervised, Riemannian,
  personalized and filtered candidates, then causal EMA. This combines
  all five proposed mechanisms, not every possible interaction.
- **Calibration-selected:** choose one of seven candidates per target using
  only T OOF five-state BA. All E results are retained, including failures.

Fold-wise temperature fits use target T OOF scores. Common activity proxy is
the v1.5 background classifier using external rest as negatives; same raw
signal shift guard fitted on target T reference. Each candidate independently
selects confidence and activity thresholds on T OOF and validation rest,
maximizing correct-and-accepted active recall with calibration task-idle
active classification <=10% and validation-rest active classification <=2%
if feasible. Otherwise minimize excess and report actual realized metrics.
T OOF smoothing sees only quality-valid windows lying entirely in held-out
trials (reset at gaps); E smoothing sees the full quality mask without
oracle trial resets. The resulting small mismatch and refit are limitations.

S060–079 rest train (20 people, every fourth window); S080–089 validation
(10 people, full cadence); S090–109 test (20 people, 40 recordings at full
cadence). The validation scores are replayed by both T OOF fits. Threshold
selection uses quality-valid validation windows. No test person enters
rest fitting. These datasets were previously explored; this is retrospective,
not blind prospective validation.

E scoring: two prespecified conditions (0 and 10 µV additive white noise
SD). Noise applied to the continuous recording samples before windowing,
so overlapping windows share perturbations; different protocol from v1.5
per-window independent noise, compare directly **within v1.6 only**.
Process all quality-valid windows regardless of label; evaluate the
matched original quality-valid labeled windows and count any newly invalid
as rejected. No E labels used for feature fitting, score smoothing, selection
or decisions. Neither accepted state nor rest-active fraction is a command.

## Results

Matched 12,132 original labeled E windows; quality-valid clean/noisy: 12,132/12,132. BA = mean participant balanced accuracy (five-state chance reference 20%).

The clean baseline reproduces v1.5 noise-augmented clean BA (43.16%). Noisy comparisons must be made within v1.6: continuous noise differs from v1.5.

| Algorithm | Clean BA | 10 µV BA | Noise change |
|---|---:|---:|---:|
| v1.5-style baseline | 43.16% | 27.64% | -15.52 pp |
| Causal temporal EMA | 44.85% | 28.53% | -16.32 pp |
| Masked paired self-supervision | 43.30% | 27.41% | -15.89 pp |
| Multi-band log-Euclidean MDM | 24.19% | 21.49% | -2.70 pp |
| Personalized transfer | 44.73% | 29.10% | -15.64 pp |
| Adaptive spectral filtering | 42.38% | 27.80% | -14.58 pp |
| Combined + temporal | 45.91% | 30.46% | -15.45 pp |
| T-selected candidate | 45.04% | 29.76% | -15.28 pp |

Highest observed clean BA: Combined + temporal (45.91%); highest observed noisy BA: Combined + temporal (30.46%). These are retrospective observations, not independently validated model selection. The automatic candidate is selected only from T OOF.

| Algorithm | Noise | Coverage | Accepted accuracy | Correct / original | Idle as active¹ | Correct active¹ |
|---|---|---:|---:|---:|---:|---:|
| v1.5-style baseline | 0 µV | 28.56% | 54.66% | 15.61% | 5.61% | 12.16% |
| v1.5-style baseline | 10 µV | 7.70% | 32.23% | 2.48% | 4.10% | 2.47% |
| Causal temporal EMA | 0 µV | 25.18% | 58.17% | 14.65% | 4.61% | 11.80% |
| Causal temporal EMA | 10 µV | 5.26% | 36.36% | 1.91% | 2.74% | 2.16% |
| Masked paired self-supervision | 0 µV | 30.32% | 55.69% | 16.89% | 6.80% | 13.97% |
| Masked paired self-supervision | 10 µV | 7.81% | 32.17% | 2.51% | 4.81% | 2.66% |
| Multi-band log-Euclidean MDM | 0 µV | 20.68% | 30.09% | 6.22% | 3.94% | 4.60% |
| Multi-band log-Euclidean MDM | 10 µV | 4.06% | 23.73% | 0.96% | 2.98% | 1.22% |
| Personalized transfer | 0 µV | 37.64% | 53.26% | 20.05% | 6.88% | 15.18% |
| Personalized transfer | 10 µV | 9.95% | 33.80% | 3.36% | 4.97% | 3.17% |
| Adaptive spectral filtering | 0 µV | 31.30% | 53.28% | 16.67% | 6.40% | 13.61% |
| Adaptive spectral filtering | 10 µV | 10.86% | 31.51% | 3.42% | 5.61% | 3.44% |
| Combined + temporal | 0 µV | 32.22% | 56.87% | 18.32% | 6.28% | 14.83% |
| Combined + temporal | 10 µV | 9.17% | 34.89% | 3.20% | 4.61% | 3.35% |
| T-selected candidate | 0 µV | 35.69% | 54.71% | 19.53% | 7.36% | 15.94% |
| T-selected candidate | 10 µV | 9.69% | 34.64% | 3.35% | 4.69% | 3.43% |

¹ Among corresponding quality-valid label groups. Coverage and correct / original are over all original E windows. Accepted accuracy is conditional.

| Algorithm | Eyes open active / all (count) | Eyes closed active / all (count) | Open coverage | Closed coverage |
|---|---:|---:|---:|---:|
| v1.5-style baseline | 0.0788% (17) | 0.1344% (29) | 3.51% | 1.90% |
| Causal temporal EMA | 0.0371% (8) | 0.0741% (16) | 3.48% | 1.77% |
| Masked paired self-supervision | 0.0324% (7) | 0.0927% (20) | 3.97% | 2.04% |
| Multi-band log-Euclidean MDM | 0.0046% (1) | 0.0185% (4) | 2.07% | 1.38% |
| Personalized transfer | 0.0602% (13) | 0.1668% (36) | 3.58% | 1.85% |
| Adaptive spectral filtering | 0.0371% (8) | 0.0741% (16) | 4.95% | 2.91% |
| Combined + temporal | 0.0417% (9) | 0.0927% (20) | 4.26% | 2.18% |
| T-selected candidate | 0.0417% (9) | 0.1297% (28) | 4.19% | 2.20% |

Rest active classifications are proxies, not actual command events. Model-windows repeated across nine models.

| Algorithm | Mean T OOF BA | Selected folds |
|---|---:|---:|
| v1.5-style baseline | 47.04% | 0 |
| Causal temporal EMA | 49.18% | 0 |
| Masked paired self-supervision | 47.35% | 1 |
| Multi-band log-Euclidean MDM | 29.32% | 0 |
| Personalized transfer | 50.94% | 4 |
| Adaptive spectral filtering | 46.96% | 1 |
| Combined + temporal | 50.80% | 3 |

Personal blend weights (fold counts): {'0.25': 2, '0.75': 2, '0.5': 4, '0.0': 1}.

| Stage | Wall-clock timing |
|---|---:|
| baseline | 0.005 ms/valid stream window |
| self supervised | 0.009 ms/valid stream window |
| riemannian | 0.006 ms/valid stream window |
| personal | 0.004 ms/valid stream window |
| adaptive filter | 0.004 ms/valid stream window |
| raw features | 1.222 ms/valid stream window |
| filtered features | 1.439 ms/valid stream window |
| fit: baseline | 18.036 s/fold |
| fit: personal | 0.264 s/fold |
| fit: self supervised | 19.041 s/fold |
| fit: riemannian | 0.068 s/fold |
| fit: adaptive filter | 17.104 s/fold |
| fit: background | 2.672 s/fold |
| fit: ssl pretrain | 1.483 s/fold |
| fit: total calibration and final wall seconds | 168.849 s/fold |

Full parallel wall-clock run: 650.0 seconds, 83,268 valid completed-window feature/score passes. Not end-to-end latency; shared scoring cost excludes background, guard, temperature and causal composition.


The original local run saved all nine folds and the aggregate JSON before a console-summary rounding typo caused a nonzero exit. The typo was fixed and the summary was rerun against the saved full metrics, which were also checked for window counts, participant counts, confusion matrices, coverage and report generation. The saved numerical results are unchanged.

## Limitations

Real motor-imagery and external rest recordings, but synthetic additive
white noise does not substitute for measured motion, emotion or electromagnetic
interference. Cross-dataset rest discrimination may reflect hardware,
montage and task differences. Rest lacks verified moment-to-moment intent
labels. Correlated overlapping windows; nine historical people and reused
datasets, no independent prospective sample. CPU timings are exploratory
wall-clock measurements (parallel fits, shared feature extraction; score
timings exclude guard, background, smoothing and feature extraction unless
explicitly listed). Smoothing may delay recognition; no actual cue-to-trigger,
physical headset or clinical validation. No raw EEG or individual models
redistributed. Previous conservative virtual-command path unchanged.

[Aggregate metrics](metrics.json) · [Offline report](report.html)
