# v2.0.0 Multi-expert noise-robust decoding and quality-aware fusion

## Reproduce

Python 3.12, CPU Torch and pinned numerical dependencies:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m neuroai.expert_fusion_benchmark --workers 2
python -m neuroai.expert_fusion_report
```
Add `--preloaded` with all 18 BNCI 2a MAT recordings and 100 PhysioNet rest
EDFs S060–109 in data/. Sources: [BNCI 2014-001](https://bnci-horizon-2020.eu/database/data-sets);
[BCI Competition IV 2a dataset description](https://www.bbci.de/competition/iv/desc_2a.pdf);
[Tangermann et al., Review of the BCI Competition IV (2012)](https://doi.org/10.3389/fnins.2012.00055);
[PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/).
No raw EEG/EOG or individual fitted profiles published.

## Frozen experimental protocol

- Nine held-person T/E folds: eight person's six T runs source, target first T
  run only. 17 electrodes, 250 Hz, 1.5 s completed windows/0.5 s stride,
  reference fit to unlabeled clean first T run per person. Exact v1.9
  clean, white and mixed conditions/seeds: T first white 10 µV, later 5–15 µV
  continuous (17100+s); E white 10 µV (161000+s); T mixed (19100+s), E mixed
  (19500+s). No E tuning. Reference labels from pre-cue fixation and imagery,
  not verified self-initiated intention.
- Extra out-of-distribution E-only condition: the third unlabeled baseline
  block of each E recording (documented eye-movement block; all nine E
  recordings contain three baseline blocks). Last three channels are EOG.
  Drop nonfinite rows, subtract channel median, divide by RMS, clip ±5,
  randomly roll/repeat with seed 20300+s, inject scaled EOG (15/sqrt(3)
  factor) through fixed decaying frontal coefficients into 17 EEG channels.
  This uses measured ocular waveforms but artificial mixing, NOT naturally
  observed EEG artifact ground truth. No EOG samples used in training,
  calibration, or as decoder features. No measured EMG library.
- Three simultaneous experts trained on identical clean/white/mixed T
  data. Geometry: five-band aligned Riemannian log tangent covariance
  and spectral descriptors, supervised linear head.
  FBCSP: five source-only generalized eigenspaces per band, one binary
  idle vs active contrast and four active one-vs-rest contrasts; 2 extreme
  eigenvectors at either end per contrast, 100 trace-normalized log-variance
  features. Covariance alignment uses person-specific unlabeled reference.
  TCN: source-only projection of 265 descriptors (five band tangent
  diagonals, original spectral powers, corrected powers from v1.9), 40-wide
  2 causal convolutions with 4 completed windows context, 8 epochs, balanced
  binary and active-only four-class losses. Freeze latent, add 90 corrected
  spectral residual features. Invalid windows reset temporal context.
  No future values, no explicit cue timing. CSP/geometry current-window
  experts; TCN contextual expert.
- Independent activity logistic head per expert: equal class weights
  within source/target task, 50/40/10% source/target/rest weights.
  Independent pooled (75/25) and target-only four-class motor heads, fit
  on active labels only; per-expert blend/temperature calibrated from
  grouped two-fold held-trial T predictions. OOF windows confined to
  complete trial; E full timeline. Unlabeled first-T reference shared
  across held trials. Final refit all target first-run trials.
- Separate convex mixtures for activity and motor: equal weights,
  fixed learned weights (regularized weighted log loss, floor .05),
  and two quality-conditioned low/high endpoint weight vectors.
  Activity OOF objective equal-weight condition and binary states,
  total task weight .90, open/closed validation rest .05 each; motor
  equal-weight conditions and four active states. Static anchor equal
  weights; dynamic anchors learned static weights and penalizes endpoint
  divergence (regularization .03). Continuous interpolation by v1.9
  reference-relative raw diagnostic severity in [0,1], no condition
  labels or test statistics. If fewer than 20 idle/active/rest windows
  in either severity half (activity) or fewer than 10 windows of every
  active class in either half (motor), fall back to global mixture.
  Mixture optimization failure falls back to anchor. All expert weights
  stay positive. Same OOF records used for blend/temperature and policy;
  results are nested tuning, not independent validation.
- Compare each expert, equal fusion, fixed fusion, quality fusion, and
  quality fusion + dynamic threshold (same forced scores as quality
  fusion). Same static gate search for the first six (activity .50–.99,
  motor confidence .30–.90, 1/2 same-class dwell); last allows nonnegative
  severity slope 0/.05/.10/.20. Constrain worst supported task idle 5%,
  rest .5%, raw reference/shift subgroups (>=10 windows); maximize worst
  clean/white/mixed correct-active recall, then mean. Sparse raw shift
  and gross shift abstain, infeasible calibration disables acceptance.
  All thresholds fit before E. Calibration constraints do not imply
  independent E or rest guarantees.
- PhysioNet rest S060–079 training, S080–089 validation (both eye states
  replayed across two OOF heads), S090–109 final test (40 recordings
  replayed across nine target folds). Compute chronological TCN features
  before subsampling rest training every fourth window. Rest labels are
  background proxy, not verified absence of intent.
- Historical v1.6–1.9 controls copied from v1.9 metrics at commit
  `f3c4e979464316d38e862267ae75b2c3141ed947`; matching original and quality
  valid counts, hash recorded. EOG has no historical controls. New
  candidates share same new experts and source/target protocol. No paired
  sample-level significance testing against historical controls.
  No prospective cohort or real-time device validation; window outputs and
  same-class bouts are not hardware commands. Prior virtual-command
  pipeline unchanged.


## Results

Matched 12,132 original E windows per condition. Quality-valid original/white/mixed/EOG:
12,132/12,132/12,132/12,132. Historical controls verified by hash and matching counts; not freshly fitted.
Full CPU benchmark: 532.5 s.

| Condition | Method | Pooled activity AUC | Binary BA | Motor BA (active) |
|---|---|---|---|---|
| Original | v2.0 Riemannian geometry | 0.736 | 67.13% | 49.48% |
| Original | v2.0 filter-bank CSP | 0.684 | 62.79% | 46.82% |
| Original | v2.0 causal TCN | 0.755 | 67.23% | 49.38% |
| Original | v2.0 equal fusion | 0.786 | 70.74% | 52.13% |
| Original | v2.0 learned fixed fusion | 0.785 | 69.92% | 52.12% |
| Original | v2.0 quality-aware fusion | 0.777 | 69.65% | 52.11% |
| White 10 µV | v2.0 Riemannian geometry | 0.551 | 53.57% | 36.25% |
| White 10 µV | v2.0 filter-bank CSP | 0.559 | 54.29% | 37.07% |
| White 10 µV | v2.0 causal TCN | 0.633 | 59.40% | 38.07% |
| White 10 µV | v2.0 equal fusion | 0.619 | 58.53% | 39.39% |
| White 10 µV | v2.0 learned fixed fusion | 0.628 | 59.11% | 39.37% |
| White 10 µV | v2.0 quality-aware fusion | 0.630 | 59.22% | 39.20% |
| Mixed simulated artifacts | v2.0 Riemannian geometry | 0.609 | 57.51% | 40.70% |
| Mixed simulated artifacts | v2.0 filter-bank CSP | 0.612 | 57.10% | 39.76% |
| Mixed simulated artifacts | v2.0 causal TCN | 0.688 | 63.56% | 41.93% |
| Mixed simulated artifacts | v2.0 equal fusion | 0.691 | 63.84% | 43.62% |
| Mixed simulated artifacts | v2.0 learned fixed fusion | 0.698 | 64.18% | 43.86% |
| Mixed simulated artifacts | v2.0 quality-aware fusion | 0.698 | 64.29% | 43.81% |
| Recorded EOG waveform injection | v2.0 Riemannian geometry | 0.702 | 62.80% | 48.81% |
| Recorded EOG waveform injection | v2.0 filter-bank CSP | 0.665 | 58.52% | 45.33% |
| Recorded EOG waveform injection | v2.0 causal TCN | 0.716 | 63.45% | 48.63% |
| Recorded EOG waveform injection | v2.0 equal fusion | 0.746 | 64.01% | 52.13% |
| Recorded EOG waveform injection | v2.0 learned fixed fusion | 0.745 | 64.82% | 52.33% |
| Recorded EOG waveform injection | v2.0 quality-aware fusion | 0.740 | 64.61% | 51.62% |

| Method | Original | White 10 µV | Mixed simulated artifacts | Recorded EOG waveform injection |
|---|---|---|---|---|
| v1.6 combined (historical) | 45.91% | 30.46% | — | — |
| v1.7 fixed (historical) | 45.49% | 30.32% | — | — |
| v1.7 adaptive (historical) | 45.49% | 30.32% | — | — |
| v1.8 dual single (historical) | 42.39% | 27.81% | — | — |
| v1.8 matched dwell (historical) | 42.39% | 27.81% | — | — |
| v1.8 calibrated dwell (historical) | 42.39% | 27.81% | — | — |
| v1.9 matched legacy + static | 41.42% | 29.15% | 31.90% | — |
| v1.9 robust features + static | 40.01% | 29.62% | 31.89% | — |
| v1.9 consistency + static | 40.00% | 29.73% | 31.78% | — |
| v1.9 consistency + dynamic | 40.00% | 29.73% | 31.78% | — |
| v2.0 Riemannian geometry | 40.25% | 27.10% | 30.77% | 33.84% |
| v2.0 filter-bank CSP | 35.54% | 26.72% | 28.55% | 29.34% |
| v2.0 causal TCN | 37.80% | 31.08% | 33.95% | 34.20% |
| v2.0 equal fusion | 42.88% | 31.41% | 34.90% | 34.68% |
| v2.0 learned fixed fusion | 41.82% | 31.86% | 35.57% | 35.75% |
| v2.0 quality-aware fusion | 41.72% | 32.05% | 35.52% | 35.45% |
| v2.0 quality fusion + dynamic gate | 41.72% | 32.05% | 35.52% | 35.45% |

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
| v2.0 Riemannian geometry | Original | 38.18% | 49.05% | 18.73% | 4.22% | 12.31% |
| v2.0 Riemannian geometry | White 10 µV | 31.90% | 29.53% | 9.42% | 9.82% | 5.94% |
| v2.0 Riemannian geometry | Mixed simulated artifacts | 34.68% | 33.97% | 11.78% | 6.13% | 6.23% |
| v2.0 Riemannian geometry | Recorded EOG waveform injection | 47.09% | 36.44% | 17.16% | 1.59% | 5.92% |
| v2.0 filter-bank CSP | Original | 21.23% | 41.93% | 8.90% | 1.35% | 3.89% |
| v2.0 filter-bank CSP | White 10 µV | 15.28% | 27.99% | 4.28% | 1.35% | 1.02% |
| v2.0 filter-bank CSP | Mixed simulated artifacts | 20.69% | 30.88% | 6.39% | 0.48% | 1.30% |
| v2.0 filter-bank CSP | Recorded EOG waveform injection | 30.14% | 32.47% | 9.78% | 0.12% | 1.19% |
| v2.0 causal TCN | Original | 11.14% | 51.33% | 5.72% | 0.08% | 0.70% |
| v2.0 causal TCN | White 10 µV | 2.60% | 51.11% | 1.33% | 0.76% | 0.91% |
| v2.0 causal TCN | Mixed simulated artifacts | 5.66% | 51.09% | 2.89% | 0.84% | 1.04% |
| v2.0 causal TCN | Recorded EOG waveform injection | 12.59% | 45.09% | 5.68% | 0.16% | 0.44% |
| v2.0 equal fusion | Original | 36.18% | 52.06% | 18.83% | 2.47% | 10.29% |
| v2.0 equal fusion | White 10 µV | 24.45% | 37.29% | 9.12% | 7.76% | 6.89% |
| v2.0 equal fusion | Mixed simulated artifacts | 28.62% | 40.84% | 11.69% | 3.50% | 5.98% |
| v2.0 equal fusion | Recorded EOG waveform injection | 45.24% | 37.24% | 16.85% | 0.68% | 4.01% |
| v2.0 learned fixed fusion | Original | 31.19% | 54.62% | 17.04% | 1.43% | 8.86% |
| v2.0 learned fixed fusion | White 10 µV | 20.63% | 40.15% | 8.28% | 7.20% | 7.03% |
| v2.0 learned fixed fusion | Mixed simulated artifacts | 24.06% | 44.16% | 10.62% | 2.78% | 6.04% |
| v2.0 learned fixed fusion | Recorded EOG waveform injection | 36.69% | 41.38% | 15.18% | 0.52% | 3.86% |
| v2.0 quality-aware fusion | Original | 22.32% | 58.09% | 12.97% | 1.19% | 6.56% |
| v2.0 quality-aware fusion | White 10 µV | 14.21% | 41.88% | 5.95% | 5.81% | 5.17% |
| v2.0 quality-aware fusion | Mixed simulated artifacts | 17.79% | 46.71% | 8.31% | 2.70% | 4.82% |
| v2.0 quality-aware fusion | Recorded EOG waveform injection | 26.78% | 44.54% | 11.93% | 0.52% | 2.67% |
| v2.0 quality fusion + dynamic gate | Original | 34.08% | 55.03% | 18.75% | 2.59% | 11.01% |
| v2.0 quality fusion + dynamic gate | White 10 µV | 18.46% | 41.61% | 7.68% | 6.68% | 6.14% |
| v2.0 quality fusion + dynamic gate | Mixed simulated artifacts | 22.77% | 45.71% | 10.41% | 3.90% | 6.17% |
| v2.0 quality fusion + dynamic gate | Recorded EOG waveform injection | 37.92% | 42.77% | 16.22% | 1.07% | 5.65% |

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
| v2.0 Riemannian geometry | 0.0695% (15) | 8 | 0.1297% (28) | 24 |
| v2.0 filter-bank CSP | 0.2363% (51) | 33 | 0.4170% (90) | 44 |
| v2.0 causal TCN | 0.0973% (21) | 19 | 0.0417% (9) | 9 |
| v2.0 equal fusion | 0.0093% (2) | 2 | 0.0232% (5) | 5 |
| v2.0 learned fixed fusion | 0.0510% (11) | 7 | 0.0741% (16) | 14 |
| v2.0 quality-aware fusion | 0.0463% (10) | 8 | 0.0556% (12) | 11 |
| v2.0 quality fusion + dynamic gate | 0.0695% (15) | 10 | 0.0602% (13) | 12 |

| Condition | Valid windows | Mean severity | Activity geometry/CSP/TCN | Motor geometry/CSP/TCN |
|---|---|---|---|---|
| Original | 12132 | 0.367 | 30.6%/12.3%/57.1% | 30.9%/17.9%/51.2% |
| White 10 µV | 12132 | 0.884 | 22.9%/9.8%/67.2% | 28.7%/19.8%/51.5% |
| Mixed simulated artifacts | 12132 | 0.911 | 22.9%/9.9%/67.3% | 28.6%/19.8%/51.6% |
| Recorded EOG waveform injection | 12132 | 0.424 | 29.6%/11.9%/58.6% | 30.8%/17.9%/51.3% |

| Method | Activity low | Activity high | Motor low | Motor high | Supported folds |
|---|---|---|---|---|---|
| v2.0 equal fusion | 33.3%/33.3%/33.3% | 33.3%/33.3%/33.3% | 33.3%/33.3%/33.3% | 33.3%/33.3%/33.3% | 0 |
| v2.0 learned fixed fusion | 28.8%/13.9%/57.3% | 28.8%/13.9%/57.3% | 31.4%/20.4%/48.2% | 31.4%/20.4%/48.2% | 0 |
| v2.0 quality-aware fusion | 37.4%/16.5%/46.1% | 23.0%/10.3%/66.8% | 31.9%/18.1%/50.0% | 28.0%/20.7%/51.3% | 9 |

| Method | Enabled folds | Slope counts | Dwell counts | Max idle | Max rest | Mean correct active (0/10/mixed) |
|---|---|---|---|---|---|---|
| v2.0 Riemannian geometry | 9 | {'0.0': 9} | {'2': 8, '1': 1} | 4.65% | 0.4776% | 15.26%/7.37%/8.66% |
| v2.0 filter-bank CSP | 9 | {'0.0': 9} | {'1': 6, '2': 3} | 4.44% | 0.4983% | 3.43%/2.07%/2.86% |
| v2.0 causal TCN | 9 | {'0.0': 9} | {'1': 9} | 2.17% | 0.4430% | 2.44%/2.03%/1.48% |
| v2.0 equal fusion | 9 | {'0.0': 9} | {'2': 5, '1': 4} | 4.65% | 0.4202% | 14.45%/8.32%/8.23% |
| v2.0 learned fixed fusion | 9 | {'0.0': 9} | {'2': 4, '1': 5} | 4.35% | 0.4251% | 13.33%/7.45%/8.85% |
| v2.0 quality-aware fusion | 9 | {'0.0': 9} | {'2': 2, '1': 7} | 4.44% | 0.4808% | 10.17%/6.13%/8.03% |
| v2.0 quality fusion + dynamic gate | 9 | {'0.05': 3, '0.1': 5, '0.0': 1} | {'2': 3, '1': 6} | 4.44% | 0.4808% | 16.60%/6.98%/8.08% |

Quality fusion and quality + dynamic gate share exactly the same forced scores. Calibration budgets do not guarantee independent E or resting EEG risk. EOG artificial coupling, no measured EMG or prospective validation. No E-dependent selection.

| Method | Original | White 10 µV | Mixed simulated artifacts | Recorded EOG waveform injection |
|---|---|---|---|---|
| v2.0 Riemannian geometry | 4.22%/12.31% | 9.82%/5.94% | 6.13%/6.23% | 1.59%/5.92% |
| v2.0 filter-bank CSP | 1.35%/3.89% | 1.35%/1.02% | 0.48%/1.30% | 0.12%/1.19% |
| v2.0 causal TCN | 0.08%/0.70% | 0.76%/0.91% | 0.84%/1.04% | 0.16%/0.44% |
| v2.0 equal fusion | 2.47%/10.29% | 7.76%/6.89% | 3.50%/5.98% | 0.68%/4.01% |
| v2.0 learned fixed fusion | 1.43%/8.86% | 7.20%/7.03% | 2.78%/6.04% | 0.52%/3.86% |
| v2.0 quality-aware fusion | 1.19%/6.56% | 5.81%/5.17% | 2.70%/4.82% | 0.52%/2.67% |
| v2.0 quality fusion + dynamic gate | 2.59%/11.01% | 6.68%/6.14% | 3.90%/6.17% | 1.07%/5.65% |

(Idle-as-active / correct-active.)

## Interpretation

All three fusion variants exceed every individual expert's forced five-state
BA in each of the four conditions in this experiment. Quality-aware fusion
sets the highest observed white-noise BA (32.05%, vs v1.9 29.73% and v1.6
30.46%), fixed fusion leads mixed (35.57%) and recorded-EOG injection
(35.75%), and equal fusion leads original (42.88%) among v2.0 variants.
Original-signal BA remains below historical v1.6 45.91%. Quality-aware
fusion is not universally superior: gains over fixed fusion are small in
white noise and fixed/equal mixtures lead other conditions. TCN receives
more mean activity weight under white/mixed than original (67.2/67.3%
vs 57.1%), consistent with its higher white-noise single-head activity AUC.
Motor fusion also improves four-class BA relative to each new individual
expert in all conditions.

White-noise correct-active window fraction rises from 2.06% (v1.9 dynamic)
to 5.17% (quality static) or 6.14% (quality + dynamic); idle-as-active rises
from 2.11% to 5.81%/6.68%, exceeding the 5% calibration criterion in
independent E. The learned fixed mixture reaches 7.03% correct active at
7.20% idle-as-active. Equal fusion has the lowest observed rest false
activity among new variants (0.0093% open/0.0232% closed), while quality +
dynamic (0.0695%/0.0602%) improves on v1.9 dynamic (0.1575%/0.1158%).
Quality-aware fusion and dynamic gate share same forced scores; changing
gate cannot claim a discrimination gain. No candidate dominates all
conditions or is ready for physical control. Retain all variants and
historical baselines; avoid retrospective selection on E.
