# v1.4.0 — robust classification and abstention

## Reproduce

Python 3.12, pinned numerical packages and CPU Torch 2.8.0:
```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.robust_transfer_benchmark --threads 3
python -m neuroai.signal_guard_benchmark --preloaded # omit --preloaded if files not cached
python -m neuroai.robust_transfer_report
```

Use `--preloaded` with all 18 T/E files in `data/bnci2a` and the 20
S050–S059 R01/R02 EDF recordings in `data/rest`. Sources: [BNCI Horizon
database](https://bnci-horizon-2020.eu/database/data-sets), 2014-001 and
[PhysioNet EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/).
The individual datasets are not redistributed under the project MIT license.

## Protocol

- Nine held-person-out T/E folds; 17 channels, 250 Hz, 1.5 s windows,
  0.5 s stride, same scoring mask as v1.1–v1.3.
- Eight source participants' T sessions train classical aligned experts and
  an eight-epoch five-token (frequency bands) Transformer with source-standardized
  covariance/power features, a single attention block, four heads, and
  class-balanced supervised loss. This is a feature-token model, not raw waveform
  decoding. Target first T run provides the same signal-only alignment reference
  and labeled windows as v1.1.
- Two deterministic trial-grouped calibration folds stratified by imagery
  state; no trial spans both folds. For each validation fold, learn source
  weights (balanced log-loss, half shrinkage toward equal weights), personal
  hierarchy and 10%/25% target-weighted direct raw logistic models on the
  other fold. Source-only Transformer never fits target data.
- Ten fixed candidates: equal classical 50/50, adaptive source mixtures with
  25/50/75% local, two direct weighted heads, Transformer alone, and three
  fixed score fusions. Select via calibration out-of-fold balanced accuracy
  (balanced NLL tie-breaker), not E. Fit temperature by calibration OOF NLL;
  choose threshold maximizing calibration accepted pooled accuracy among
  thresholds with at least 60% OOF coverage (deterministic tie-break).
  Refit on full first T labels after selection; calibration may shift after refit.
- Report forced five-class mean participant balanced accuracy, pooled accuracy,
  recall and confusion matrix for each fixed candidate and the calibration-selected
  model. Report selective coverage, accepted pooled accuracy, correct-and-accepted
  fraction among all windows, class coverage, accepted macro class accuracy
  (undefined if any class has no accepted windows). Report fixed threshold curve
  plus calibration-derived thresholds. ECE, Brier and NLL on E are diagnostic
  only; do not tune against E.
- Stress: add deterministic Gaussian white noise of standard deviation 10 µV
  to the same original valid labeled E windows, quality-screen again, evaluate
  unchanged selected model and threshold. Not measured environmental disturbance
  or emotion. Separately replay 20 existing eyes-open/closed PhysioNet EDF
  rest recordings across all nine target models, 180 model-recordings. Resampling
  and channel mapping match prior external rest replay. Compare forced active
  and accepted active classifications over all windows. Rest has no intentional
  motor-imagery cue or ground-truth idle label; these are unwanted-active proxies,
  not command events. No fit or threshold adjustment on rest.

## Follow-up raw signal guard

After seeing that confidence-only rejection accepts incorrect perturbed E windows, a separate raw amplitude/spectral-shift guard was added. Fit upper limits (99.5th percentile or median + 5 scaled MAD, whichever is greater) to the target first T reference only. Test the original quality screen and guard on matched clean E and synthetic 5/10/15 µV added noise, plus historical resting EEG. The 10 µV seed matches the main stress test. This is a post-observation diagnostic, not an independent blind evaluation. Report guard-only coverage; no combined classification metrics are claimed. The developer API applies confidence AND guard checks.

Both datasets were used historically. No independent new cohort, emotional-state
annotation, physical headset or clinical validation. Overlapping windows are
correlated. The existing conservative virtual-command path is unchanged; the
new model only classifies or abstains. Accepted scores are not guarantees of
safety or correct intentions.

[Aggregate metrics](metrics.json) · [Offline report](report.html)

## Results

| Candidate | Mean participant BA | Pooled accuracy |
|---|---:|---:|
| classic50 | 42.25% | 42.72% |
| adaptive25 | 38.48% | 39.12% |
| adaptive50 | 43.00% | 43.49% |
| adaptive75 | 43.98% | 44.35% |
| raw10 | 39.53% | 39.78% |
| raw25 | 40.83% | 41.08% |
| transformer | 35.85% | 36.07% |
| transformer_mix | 43.09% | 43.50% |
| raw_mix | 42.77% | 43.12% |
| triple | 43.04% | 43.40% |
| selected | 43.82% | 44.16% |

The equal classical baseline matches v1.1 exactly. The selected model uses the T-only OOF procedure; fixed adaptive75 has the best observed BA but is not independently selected. Historical v1.2 43.96% is not rerun here.

Calibration-derived confidence threshold: 79.95% coverage, 46.97% accepted pooled accuracy, 37.55% correct-and-accepted fraction among all clean windows. ECE 0.0770 -> 0.0836; NLL 1.4356 -> 1.3758; Brier 0.7109 -> 0.6896. Calibration is mixed, not a guarantee.

| Threshold | Coverage | Accepted pooled accuracy | Correct / all windows |
|---|---:|---:|---:|
| 0.0 | 100.00% | 44.16% | 44.16% |
| 0.3 | 93.03% | 45.71% | 42.52% |
| 0.4 | 68.33% | 51.74% | 35.35% |
| 0.5 | 47.63% | 57.51% | 27.39% |
| 0.6 | 31.32% | 62.61% | 19.61% |
| 0.7 | 19.39% | 66.81% | 12.96% |
| 0.8 | 10.60% | 71.62% | 7.59% |

At 10 µV synthetic noise the forced BA drops to 22.31%, while confidence-only coverage rises to 94.02% and accepted pooled accuracy drops to 22.45%. This failure motivated the separate follow-up guard.

| Synthetic noise SD | Original quality coverage | Signal guard coverage |
|---|---:|---:|
| 0 µV | 100.00% | 76.47% |
| 5 µV | 100.00% | 58.64% |
| 10 µV | 100.00% | 25.98% |
| 15 µV | 100.00% | 16.96% |

| Rest state | Forced active fraction | Accepted active fraction (confidence only) | Signal guard coverage alone |
|---|---:|---:|---:|
| eyes_open | 71.88% | 56.55% | 18.03% |
| eyes_closed | 80.17% | 66.33% | 23.23% |

Signal guard rejects shifted signals but also rejects clean E windows; it does not guarantee correct states. Rest metrics are proxy classifications, not command events. No combined guarded accuracy has been measured.
