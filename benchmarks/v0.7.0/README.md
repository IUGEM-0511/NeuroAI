# NeuroAI v0.7.0 — Reliability and independent resting EEG

## Protocol

1. Use the same continuous BNCI 2a 1.5 s window, 0.5 s step and 17 motor electrodes as v0.6. The new personalized classifier trains only on T: fully stable motor-imagery windows are active; pre-cue and other nonactionable/transition windows serve as conservative negative proxies. Expert artifact labels exclude corresponding training windows; they do not enter inference. Where all three documented baseline blocks precede six task runs and first-block length is plausible, add the first (eyes-open) block. Eight eligible T files contribute laboratory rest. Hold out the last T task run per participant and final quarter of each eligible baseline recording (no overlapping windows across split). Use those T data exclusively for model/gate selection; then refit all T. Total 39,228 calibration windows, including 1,826 lab rest.
2. The v0.6 bandwise regularized covariance/log-spectral features are preserved. Add one-vs-rest generalized eigen spatial filters (two per class and band), log projected variance and a regularized logistic intent branch. Covariance and spatial classifier probability fusion selected by mean per-participant four-class BA on T validation: covariance weight 0.75. Activity classifier uses both active and negative proxies. Outputs are scores, not calibrated probability guarantees.
3. T validation fixed grid of 96 policies trades off false command events against correct active command events. Objectives: idle event rate ≤1%, transition proxy ≤2%, lab rest ≤0.5%, maximize correct active command-event rate among feasible policies. Dwell and release are sequential, cooldown fixed. Selected {'active': 0.8, 'intent': 0.5, 'margin': 0.05, 'dwell': 2, 'release': 0.35, 'release_windows': 2, 'cooldown': 3}; T validation idle 0.49%, transition 1.45%, rest 0.45%; constraints met=True. These are T-only thresholds, not promises for E.
4. E full regular-grid retrospective replay after freezing models and thresholds. No cue, label, or artifact flag is passed to the gate; fixed quality screen evaluates signal windows. No attempt to tune E or the new baseline set. E is the previously reported historical cohort, not fresh participants.
5. New external rest challenge: predefined EEGMMIDB participants 80–109 (30 people), run 1 eyes open, run 2 eyes closed, 60 EDF files sampled 160 Hz. Align channel labels and convert volts to µV using MNE, resample each completed 1.5 s window separately to 250 Hz (no future samples). Fixed 0.5 s step. Replay each recording against all nine frozen 2a v0.6 profiles and all nine frozen v0.7 profiles. This evaluates cross-dataset rejection on **new resting recordings**, not freely moving or spontaneous action use, and not motor imagery accuracy. The PhysioNet people were represented in earlier motor imagery benchmarks, but these baseline recordings were not used for the v0.7 training/selection. No participant identity overlap is asserted or relied on between datasets.

## Results

| Metric | v0.6 | v0.7 |
|---|---:|---:|
| Five-state mean participant BA | 49.55% | 39.29% |
| Pre-cue idle command events | 55 (2.19%) | 20 (0.80%) |
| Unscored transition/artifact commands | 1,607 | 411 |
| Active command-window rate | 10.61% | 5.11% |
| Accuracy among active issued commands | 66.47% | 75.15% |
| Independent rest commands / model-minute | 13.246 | 2.361 |

The matched five-state E score is calculated on 12,132 valid labeled windows, continuous 41,634. These overlap and are not independent trials. Unscored events include transition, artifact-flagged and other unlabeled windows; cannot all be called false commands. Pre-cue idle is a task fixation proxy. Successful active commands: 369 / 491; 9,618 active-labeled windows. Reduction in command events can also result from more abstention; compare coverage and conditional accuracy.

### New recorded rest test

| Baseline | Files | Model-minutes | v0.6 events | v0.7 events | v0.6 events/min | v0.7 events/min |
|---|---:|---:|---:|---:|---:|---:|
| Eyes Open | 30 | 269.9 | 3,519 | 638 | 13.041 | 2.364 |
| Eyes Closed | 30 | 269.8 | 3,630 | 636 | 13.452 | 2.357 |
| Combined | 60 | 539.7 | 7,149 | 1,274 | 13.246 | 2.361 |

Each baseline file is replayed nine times per version; denominator is decision-window duration summed across model × recording pairs. The 539.7 model-minutes do not mean 539.7 unique recording minutes, independent events, or distinct people. The rate is an offline command event count per simulated model-minute, not a validated daily use safety rate.

## Input and optional device adapter

`ReliableStream` provides ordered chunk decoding and a latched stop. A released command cannot repeat until two consecutive low-activity windows; signal invalidity does not itself rearm. `TimestampedInput` explicitly maps channel labels to the fixed montage, converts declared V/mV/µV units, rejects duplicate/missing channels and wrong nominal rate, and stops on timestamp reversal/gap, invalid metadata or rate deviation. Optional `LSLReader` selects an explicit source ID with consent, rejects ambiguous source, validates full channel metadata, stops on clock reset, loss or no new data for one second. There is no automatic hardware reconnect. Source device timestamps, units, real sampling rate and montage must be confirmed by the integrator. The decoder is not a medical device and sends only virtual command results.

```python
from neuroai.reliable_stream import load_reliable_profile, ReliableStream, connect_lsl
model, weight, policy = load_reliable_profile("reports/v0.7.0/local_profiles.json", 1)
# Explicit consent and a verified source ID are required for any real input.
decoder = ReliableStream(model, weight, policy, consent=True)
# reader = connect_lsl("your-exact-source-id", decoder, consent=True)
# events = reader.poll()
# reader.close()
```

Actual local pylsl 1.20.1 SDK loopback passed: synthetic 500-row signal, two completed decode windows, explicit stop. A separate mock-inlet suite tests watchdog, clock reset, metadata, gap and consent. No actual headset or physical hardware device was tested. Environment multicast discovery had warnings, but same-host synthetic loopback succeeded.

## Reproduce

Python 3.12, CPU, no paid API. From repo root:

```bash
python -m pip install -r requirements-benchmark.txt
python -m neuroai.reliable_benchmark --regenerate-old --output reports/v0.7.0
python -m neuroai.reliable_report --directory reports/v0.7.0
python -m unittest discover -s tests -p 'test_reliable_v07.py' -v
# Optional synthetic LSL SDK test:
python -m pip install -r requirements-lsl.txt
python -m neuroai.lsl_loopback
```

The v0.6 reference models are regenerated from T only if absent. First run downloads 18 2a MAT recordings and 60 baseline EDF files; all inputs, model weights, and subject-level outputs remain local. Public report and Actions artifact contain aggregate results only.

References: [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/); [BCI Competition IV 2a](https://www.bbci.de/competition/iv/desc_2a.pdf); [pylsl SDK](https://github.com/labstreaminglayer/pylsl); [filter bank CSP](https://doi.org/10.3389/fnins.2012.00039).
