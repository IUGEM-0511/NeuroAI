# NeuroAI v0.8.0 — Personalized activity decoding

## Protocol and model selection

- Same 17 motor-area electrodes, 250 Hz sample rate, 1.5-second trailing windows and 0.5-second stride as v0.7.
- Train individual models on T task runs 1–4, validate on runs 5–6. Eligible documented T eyes-open rest blocks contribute first 75% to fitting and final 25% to validation; eight participants contribute rest. For model refitting use all T: 39,228 windows including 1,826 lab-rest windows. Known artifact labels exclude training windows; neither cue nor reference truth is used during inference.
- v0.7 broad active/nonactionable logistic head and v0.7 covariance/CSP intent heads are retained. Additional fixation-vs-stable-imagery logistic head fits the labeled fixation and imagery training windows using the same T reference. For five-state window classification the selection blends activity scores by mean participant balanced accuracy on T validation; selected broad-risk weight 0.00 (zero means fixation head only). Intent covariance weight 0.50 selected using active T-validation balanced accuracy.
- Command policy selection is separate from five-state window classification. Search 576 combinations of head mixture, causal EWMA, activity threshold, intent confidence, margin, dwell, release; use held-back T only. Constrain idle <=1%, transition <=2% and lab rest <=0.5%, prioritize correct active event rate. Selected global policy: `{"risk_weight": 0.5, "smooth": 0.6, "active": 0.7, "intent": 0.5, "margin": 0.05, "dwell": 2, "release": 0.3, "release_windows": 2, "cooldown": 3}`. T validation idle 0.24%, transition 1.62%, rest 0.45%, correct active event rate 5.31%; constraints met: True. These limits apply to T validation, not a safety guarantee.
- Restricted personalized threshold offsets within 0.15 of the common activity threshold were considered with the other hyperparameters fixed. Keep offsets only if the aggregate T constraints remain satisfied and total correct events improve. 0 of 9 individualized threshold changes selected. The classifier is still separately calibrated for each participant. No online retraining or evaluation-label adaptation.
- EWMA initializes from first valid score of each run, updates only from completed windows; invalid input resets confidence memory but never by itself rearms a previously issued command. Both scalar streaming and vectorized calibration grid share the same dwell and release semantics; parity tested.
- Freeze choices then refit all T; evaluate the entire E stream once for both versions. This is a historical cross-session regression test, not a new blind motor imagery cohort. Matched v0.7 frozen profiles are regenerated from T if absent. Aggregate v0.7 baseline reproduced exactly for the original E event counts.

## Matched E results

| Metric | v0.7 | v0.8 |
|---|---:|---:|
| Five-state mean participant BA | 39.29% | 50.42% |
| Pre-cue idle command events | 20 (0.80%) | 11 (0.44%) |
| Unscored transition/artifact commands | 411 | 445 |
| Active command-window rate | 5.11% | 6.05% |
| Accuracy among active issued commands | 75.15% | 80.76% |
| Correct active events | 369 | 470 |
| Trials with a correct command | 15.58% | 19.85% |
| Median first correct delay (conditional) | 2.292 s | 2.440 s |
| Matched external rest events/model-minute | 2.361 | 1.338 |
| New external rest events/model-minute | 2.161 | 1.244 |

E includes 41,634 windows with 12,132 valid labeled, 9,618 stable active, 2,514 pre-cue, and 29,502 other windows. Window overlap means observations are not independent trials. Out of 2,368 trials with stable labeled task imagery, 369 v0.7 vs 470 v0.8 have at least one correct command in the stable interval. First correct delay is measured relative to the reference imagery interval start (2.5 seconds after trial start), conditional on correct command, not computational latency. The E labels are used only for evaluation. Lower idle events and increased correct action coverage are accompanied by increased median delay and more unscored transition/artifact events. Unscored events are not all known errors.

## Real resting EEG

| Rest cohort | Files | Model-minutes | v0.7 commands | v0.8 commands | v0.7 / min | v0.8 / min |
|---|---:|---:|---:|---:|---:|---:|
| matched_80_109 eyes open | 30 | 269.9 | 638 | 374 | 2.364 | 1.386 |
| matched_80_109 eyes closed | 30 | 269.9 | 636 | 348 | 2.357 | 1.290 |
| new_70_79 eyes open | 10 | 90.0 | 193 | 115 | 2.144 | 1.278 |
| new_70_79 eyes closed | 10 | 90.0 | 196 | 109 | 2.178 | 1.211 |
| Matched total | 60 | 539.7 | 1,274 | 722 | 2.361 | 1.338 |
| New total | 20 | 180.0 | 389 | 224 | 2.161 | 1.244 |

Matched cohort EEGMMIDB 80–109: same 60 runs 1/2 as v0.7. New predeclared 70–79 cohort: 20 additional eyes-open/closed baseline files not used for this model or threshold selection. They are new resting recordings for the project benchmark, not necessarily new participants relative to all earlier imagery datasets. MNE validates 160 Hz and channel names, converts to microvolts and resamples completed windows only; no future-window samples. Each record is replayed against all nine frozen profiles per version. The exposure denominator is summed model-minutes, not unique recording minutes or independent people. No imagery accuracy can be measured on these resting runs. No physiological or clinical interpretation of these results is asserted.

## Real-time virtual decoder

```python
from neuroai.adaptive_stream import load_adaptive_profile, AdaptiveStream
from neuroai.reliable_stream import connect_lsl
args = load_adaptive_profile("reports/v0.8.0/local_profiles.json", 1)
decoder = AdaptiveStream(*args, consent=True)
# Explicitly verified EEG source and metadata required:
# reader = connect_lsl("your-exact-source-id", decoder, consent=True)
# events = reader.poll()
# reader.close()
```
The decoder reuses the v0.7 metadata, timestamp, watchdog, consent, and stop guards. It outputs virtual command events only. Local pylsl 1.20.1 loopback with 500 synthetic samples and two decoded windows passed; network multicast warnings in the environment but same-host stream succeeded. No real headset or actuator was connected.

## Reproduce

Python 3.12, CPU, public data, no paid API. From repository root:

```bash
python -m pip install -r requirements-benchmark.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m neuroai.adaptive_benchmark --fresh-rest --workers 2
python -m neuroai.adaptive_report --directory reports/v0.8.0
python -m unittest discover -s tests -p 'test_adaptive_v08.py' -v
python -m pip install -r requirements-lsl.txt
python -m neuroai.lsl_loopback --adaptive
```

The optional fresh-rest flag is required to reproduce both rest cohorts. First run downloads 18 BNCI 2a MAT and 80 EDF recordings. Reproducing v0.7 profiles adds training on T, not E. The manual GitHub Actions workflow makes an aggregate-only artifact. All individual recordings and model parameters remain local; public metrics are cohort aggregates only.
References: [BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf), [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/), [pylsl](https://github.com/labstreaminglayer/pylsl).
