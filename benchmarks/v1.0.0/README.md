# NeuroAI v1.0.0 — conservative research framework and cross-person experiment

## Frozen matched replay

Use frozen all-T v0.8 and v0.9 profiles. v1 retains the hybrid five-state classifier scores selected in T by v0.9 and explicitly restores the v0.8 classical command policy, by default. Compare against v0.9 experimental policy on the same E continuous stream. No E labels enter inference, and v1 does not re-optimize thresholds on E. Historical dataset was used in previous development; this is a paired regression, not an unseen-cohort test. 17 motor electrodes, 250 Hz, trailing 1.5 s windows, 0.5 s stride.

| Metric | v0.9 | v1.0 |
|---|---:|---:|
| Five-state mean participant BA | 50.49% | 50.49% |
| Pre-cue idle command events | 12 (0.48%) | 11 (0.44%) |
| Unscored transition/artifact commands | 462 | 445 |
| Active command-window rate | 6.42% | 6.05% |
| Accuracy among active issued commands | 76.82% | 80.76% |
| Correct active events | 474 | 470 |
| Trials with a correct active command | 20.02% | 19.85% |
| Median first correct delay (conditional) | 2.428 s | 2.440 s |
| Matched rest events/model-minute | 1.327 | 1.291 |
| New rest events/model-minute | 1.390 | 1.357 |


41,634 windows including 12,132 valid labeled windows and 2,368 eligible trials. Overlapping windows are not independent. Default v1 matches the v0.8 counts exactly (11 idle, 470 correct active, 445 unscored). The hybrid display classification is unchanged from v0.9; gains in accepted precision reflect restoring the old policy, not a new classifier. Delay conditional on correct command measured from defined imagery interval onset, not computing latency. Lower false rest rates and higher issued accuracy trade off against slightly lower trial coverage and longer conditional delay. Unscored transition/artifact events are not known false commands.

## Exploratory cross-person calibration

| Exploratory condition | Mean participant five-state BA |
|---|---:|
| Pooled other eight T participants, zero target T | 29.67% |
| Pooled + first target T run | 39.44% |
| Full T hybrid reference (different architecture) | 50.49% |

For each of nine folds, the source pooled fit uses all six labeled task runs of eight other participants' T data; mean 10590.2 windows per fit. No data from the target participant enters this pooled model. Use the fixed v0.6-style geometric hierarchy (covariance/log-spectral features, two logistic heads). For one-target-run calibration fit a separate same-architecture model using solely the target's first T task run; 2,023 such windows across nine folds. Fixed arithmetic 50/50 fusion of the pooled and local model probabilities, predeclared before E; no E-based choice. Both score the same E stable labeled windows; 9 targets, 12,132 test windows. Fully personalized v0.9 hybrid display scores are the architecture-and-data reference; they are not a controlled isolated measure of training data quantity. Earlier architecture exploration used this historical cohort, so no blind prospective/general clinical claim. No zero-target or one-run virtual command policy is released because reliability was not assessed for those models.

## Recorded external resting EEG

| Rest cohort | Files | Model-minutes | v0.9 events | v1.0 events | v0.9 / min | v1.0 / min |
|---|---:|---:|---:|---:|---:|---:|
| matched_60_109 eyes open | 50 | 449.70 | 613 | 597 | 1.363 | 1.328 |
| matched_60_109 eyes closed | 50 | 449.85 | 581 | 564 | 1.292 | 1.254 |
| new_50_59 eyes open | 10 | 89.85 | 131 | 128 | 1.458 | 1.425 |
| new_50_59 eyes closed | 10 | 90.00 | 119 | 116 | 1.322 | 1.289 |
| Matched total | 100 | 899.55 | 1,194 | 1,161 | 1.327 | 1.291 |
| New total | 20 | 179.85 | 250 | 244 | 1.390 | 1.357 |

100 matched recordings from EEGMMIDB participants 60–109, plus 20 predeclared participants 50–59 runs 1/2 (new resting records, not necessarily new people relative to earlier work). Resample each completed 160 Hz window to 250 Hz; exact electrode montage and microvolt conversion verified. Each record replayed with nine frozen profiles. Model-minutes sum profile-by-recording exposure, not unique recording minutes or independent participants. No resting EEG used in model fitting or policy selection. Rest commands decreased relative to the selected v0.9 experimental gate. These rates are not safety validation.

## Reproduce

Install dependencies (CPU torch 2.8.0 and pinned benchmark requirements; local Python 3.12). If previous profiles are absent, run the training-only mode, which generates them without evaluating E or external rest. The weight files stay local.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.hybrid_benchmark --train-only --workers 3 --torch-threads 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.framework_benchmark --fresh-rest --workers 3
python -m neuroai.framework_report --directory reports/v1.0.0
python -m unittest discover -s tests -p 'test_framework_v10.py' -v
```

Local tests: 46 v0.6–v1.0 tests, wheel build and installed-package resource/doctor verification, 30 s local real replay (58 valid windows, 1 virtual command) through new API, SDK LSL loopback using pylsl 1.20.1 with synthetic 500 samples / two decisions. No physical headset. See [API guide](../../docs/API.md). Only aggregate results published. MIT license applies to project software and documentation, not independent data or third-party dependencies.

References: [BNCI 2a](https://www.bbci.de/competition/iv/desc_2a.pdf), [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/).
